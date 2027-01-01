import json
import threading
import time
import tkinter as tk
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import mido
from pythonosc.udp_client import SimpleUDPClient
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import ThreadingOSCUDPServer

torch.set_num_threads(1)

OSC_IP = '127.0.0.1'
OSC_SEND_PORT = 11000   # Входной порт AbletonOSC
OSC_RECV_PORT = 11001   # Порт ответов AbletonOSC

BLOCKED_PARAM_NAMES = {'device on', 'on', 'speaker'}

class FastKnobVAE(nn.Module):
    def __init__(self, flat_dim, latent_dim=24):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2)
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, flat_dim),
            nn.Sigmoid()
        )
        self.current_z = torch.randn(1, latent_dim) * 0.7

    def generate_scene(self, num_channels, steps, creativity=1.0, prev_end=None, blend_steps=24, jump=False):
        with torch.no_grad():
            if jump:
                self.current_z = torch.randn(1, 24) * creativity
            else:
                drift = torch.randn(1, 24) * (0.35 * creativity)
                self.current_z = torch.clamp(0.88 * self.current_z + drift, -2.5, 2.5)

            coarse = self.decoder(self.current_z).squeeze(0).numpy().reshape(num_channels, steps)
            coarse = np.nan_to_num(coarse, nan=0.5, posinf=1.0, neginf=0.0)

            x_old = np.linspace(0, 96, steps, endpoint=False)
            x_new = np.arange(96)
            scene = np.array([np.interp(x_new, x_old, coarse[c]) for c in range(num_channels)], dtype=np.float32)

            if prev_end is not None and blend_steps > 0:
                safe_prev = np.nan_to_num(prev_end, nan=0.5, posinf=1.0, neginf=0.0)
                for step in range(blend_steps):
                    alpha = step / float(blend_steps)
                    scene[:, step] = (1.0 - alpha) * safe_prev + alpha * scene[:, step]

            scene = np.nan_to_num(scene, nan=0.5, posinf=1.0, neginf=0.0)
            return np.clip(scene, 0.0, 1.0)

with open('osc_map.json', 'r', encoding='utf-8') as f:
    osc_map = json.load(f)

checkpoint = torch.load('multi_cc_vae.pth', weights_only=True)
num_channels = checkpoint['num_channels']
steps = checkpoint['steps']
active_slots = len(osc_map)

weights_have_nan = any(not torch.isfinite(tensor).all().item() for tensor in checkpoint['state_dict'].values())

track_names = []
for item in osc_map:
    t_name = item.get('path', 'Unknown').split(' -> ')[0].strip()
    item['track'] = t_name
    item['valid_param'] = True
    item['is_quantized'] = False
    if t_name not in track_names:
        track_names.append(t_name)

track_enabled_state = {t: True for t in track_names}

model = FastKnobVAE(flat_dim=num_channels * steps, latent_dim=24)
model.load_state_dict(checkpoint['state_dict'])
model.eval()

osc_client = SimpleUDPClient(OSC_IP, OSC_SEND_PORT)

SEND_EVERY_N_TICKS = 2

history = deque(maxlen=20)
osc_log_buffer = deque(maxlen=16)
log_lock = threading.Lock()
state_lock = threading.Lock()

if weights_have_nan:
    osc_log_buffer.append('[WARN] В файле multi_cc_vae.pth обнаружены NaN! Переобучите модель через train_osc.py.')

packets_sent_total = 0
packets_sent_window = 0

current_scene = model.generate_scene(num_channels, steps, creativity=1.0, jump=True)
history.append(current_scene.copy())
last_values = np.full(num_channels, -10.0, dtype=np.float32)

bars_interval = 4
creativity_val = 1.0
stepped_mode = False
force_new_flag = False
revert_flag = False

def append_log_line(text_line):
    with log_lock:
        osc_log_buffer.append(text_line)

def sync_live_parameter_ranges():
    """Находит дорожки, устройства и параметры по именам в AbletonOSC, сохраняя рабочие диапазоны из .als."""
    live_track_names = []
    track_devices_cache = {}
    param_names_cache = {}
    mins_cache = {}
    maxs_cache = {}
    quant_cache = {}
    got_reply = threading.Event()
    recv_lock = threading.Lock()

    def on_any(addr, *args):
        got_reply.set()

    def on_track_names(addr, *args):
        nonlocal live_track_names
        got_reply.set()
        with recv_lock:
            live_track_names = [str(a) for a in args]

    def on_dev_names(addr, *args):
        got_reply.set()
        if len(args) >= 1:
            with recv_lock:
                track_devices_cache[int(args[0])] = [str(a) for a in args[1:]]

    def on_param_names(addr, *args):
        got_reply.set()
        if len(args) >= 2:
            with recv_lock:
                param_names_cache[(int(args[0]), int(args[1]))] = [str(a) for a in args[2:]]

    def on_mins(addr, *args):
        got_reply.set()
        if len(args) >= 2:
            with recv_lock:
                mins_cache[(int(args[0]), int(args[1]))] = list(args[2:])

    def on_maxs(addr, *args):
        got_reply.set()
        if len(args) >= 2:
            with recv_lock:
                maxs_cache[(int(args[0]), int(args[1]))] = list(args[2:])

    def on_quant(addr, *args):
        got_reply.set()
        if len(args) >= 2:
            with recv_lock:
                quant_cache[(int(args[0]), int(args[1]))] = list(args[2:])

    disp = Dispatcher()
    disp.set_default_handler(on_any)
    disp.map('/live/song/get/track_names', on_track_names)
    disp.map('/live/track/get/devices/name', on_dev_names)
    disp.map('/live/device/get/parameters/name', on_param_names)
    disp.map('/live/device/get/parameters/min', on_mins)
    disp.map('/live/device/get/parameters/max', on_maxs)
    disp.map('/live/device/get/parameters/is_quantized', on_quant)

    try:
        server = ThreadingOSCUDPServer(('0.0.0.0', OSC_RECV_PORT), disp)
    except OSError as e:
        append_log_line(f'[WARN] Порт {OSC_RECV_PORT} занят: {e}')
        return

    threading.Thread(target=server.serve_forever, daemon=True).start()

    osc_client.send_message('/live/song/get/track_names', [])
    if not got_reply.wait(timeout=1.5):
        append_log_line(f'[ERR] Нет ответа от AbletonOSC на порту {OSC_RECV_PORT}!')
        return

    time.sleep(0.15)
    append_log_line(f'[SYNC] Ableton ответил! Дорожек в проекте: {len(live_track_names)}')
    name_to_live_tid = {name.strip(): idx for idx, name in enumerate(live_track_names)}

    needed_tids = set()
    for item in osc_map:
        if item['osc_address'] != '/live/device/set/parameter/value':
            continue
        t_name = item['track'].strip()
        if t_name in name_to_live_tid:
            tid = name_to_live_tid[t_name]
            item['osc_args_prefix'][0] = tid
            needed_tids.add(tid)
        else:
            append_log_line(f"[SKIP] Дорожка '{t_name}' не найдена в Ableton")
            item['valid_param'] = False

    for tid in needed_tids:
        osc_client.send_message('/live/track/get/devices/name', [tid])
        time.sleep(0.03)
    time.sleep(0.3)

    device_pairs = []
    for tid in needed_tids:
        devs = track_devices_cache.get(tid, [])
        for did in range(len(devs)):
            device_pairs.append((tid, did))

    for tid, did in device_pairs:
        osc_client.send_message('/live/device/get/parameters/name', [tid, did])
        osc_client.send_message('/live/device/get/parameters/min', [tid, did])
        osc_client.send_message('/live/device/get/parameters/max', [tid, did])
        osc_client.send_message('/live/device/get/parameters/is_quantized', [tid, did])
        time.sleep(0.03)

    time.sleep(0.8)

    updated = 0
    disabled = 0
    for item in osc_map:
        if item['osc_address'] != '/live/device/set/parameter/value':
            continue
        if not item.get('valid_param', True):
            disabled += 1
            continue

        tid = int(item['osc_args_prefix'][0])
        target_name = item.get('name', '').strip()
        target_low = target_name.lower()

        if target_low in BLOCKED_PARAM_NAMES:
            item['valid_param'] = False
            disabled += 1
            continue

        devs = track_devices_cache.get(tid, [])
        parts = [p.strip().lower() for p in item.get('path', '').split(' -> ')]

        candidate_dids = []
        for did_idx, dname in enumerate(devs):
            if dname.strip().lower() in parts:
                candidate_dids.append(did_idx)
        for did_idx in range(len(devs)):
            if did_idx not in candidate_dids:
                candidate_dids.append(did_idx)

        matched_did = None
        matched_pid = None

        # Специальное правило для макросов Ableton Rack (MacroControls.N -> индекс N + 1 строго в Rack-устройстве)
        if target_low.startswith('macrocontrols.'):
            try:
                macro_num = int(target_low.split('.')[1])
                target_pid_in_rack = macro_num + 1
                for did_idx, dname in enumerate(devs):
                    dname_low = dname.strip().lower()
                    p_names = param_names_cache.get((tid, did_idx), [])
                    if 'rack' in dname_low and target_pid_in_rack < len(p_names):
                        matched_did = did_idx
                        matched_pid = target_pid_in_rack
                        break
            except (IndexError, ValueError):
                pass

        # Обычный поиск по имени (игнорируя пробелы, чтобы SyncedRate == Synced Rate)
        if matched_pid is None:
            norm_target = target_low.replace(' ', '').replace('_', '')
            for did_idx in candidate_dids:
                p_names = param_names_cache.get((tid, did_idx), [])
                for idx_live, live_pname in enumerate(p_names):
                    if idx_live == 0 or live_pname.strip().lower() in BLOCKED_PARAM_NAMES:
                        continue
                    norm_live = live_pname.strip().lower().replace(' ', '').replace('_', '')
                    if norm_live == norm_target:
                        matched_did = did_idx
                        matched_pid = idx_live
                        break
                if matched_pid is not None:
                    break

                for idx_live, live_pname in enumerate(p_names):
                    if idx_live == 0 or live_pname.strip().lower() in BLOCKED_PARAM_NAMES:
                        continue
                    norm_live = live_pname.strip().lower().replace(' ', '').replace('_', '')
                    if len(norm_target) >= 3 and (norm_target in norm_live or norm_live in norm_target):
                        matched_did = did_idx
                        matched_pid = idx_live
                        break
                if matched_pid is not None:
                    break

        if matched_did is None or matched_pid is None or matched_pid == 0:
            append_log_line(f"[MISS] Не найден '{target_name}' (путь: {item.get('path')})")
            item['valid_param'] = False
            disabled += 1
            continue

        item['osc_args_prefix'][1] = matched_did
        item['osc_args_prefix'][2] = matched_pid

        mins = mins_cache.get((tid, matched_did), [])
        maxs = maxs_cache.get((tid, matched_did), [])
        quants = quant_cache.get((tid, matched_did), [])

        if 0 <= matched_pid < len(mins) and 0 <= matched_pid < len(maxs):
            real_min = float(mins[matched_pid])
            real_max = float(maxs[matched_pid])
            if np.isfinite(real_min) and np.isfinite(real_max) and real_max > real_min:
                map_min, map_max = float(item['range'][0]), float(item['range'][1])
                # Сохраняем суженный рабочий диапазон из .als (например, [6..12] для SyncedRate),
                # если он лежит внутри реальных границ Ableton [real_min..real_max]
                if real_min <= map_min < map_max <= real_max:
                    item['range'] = [map_min, map_max]
                else:
                    item['range'] = [real_min, real_max]
                item['is_quantized'] = bool(quants[matched_pid]) if matched_pid < len(quants) else False
                append_log_line(f"[OK] '{target_name}' -> dev={matched_did}, param={matched_pid} {item['range']}")
                updated += 1
            else:
                item['valid_param'] = False
                disabled += 1
        else:
            item['valid_param'] = False
            disabled += 1

    append_log_line(f'[SYNC] Итог: подтверждено — {updated}, отключено — {disabled}')

def send_and_log_osc(label_name, address, payload):
    global packets_sent_total, packets_sent_window
    osc_client.send_message(address, payload)
    ts = time.strftime('%H:%M:%S')
    formatted_args = [round(x, 4) if isinstance(x, float) else x for x in payload]
    line = f'[{ts}] {label_name:<18} | {address} {formatted_args}'
    with log_lock:
        osc_log_buffer.append(line)
        packets_sent_total += 1
        packets_sent_window += 1

def scale_to_param_range(norm_val, item):
    p_min, p_max = float(item['range'][0]), float(item['range'][1])
    if not np.isfinite(p_min) or not np.isfinite(p_max) or p_max <= p_min:
        return 0.0
    if not np.isfinite(norm_val):
        norm_val = 0.5
    val = p_min + float(norm_val) * (p_max - p_min)
    if item.get('is_quantized', False):
        val = float(round(val))
    return float(np.clip(val, p_min, p_max))

def send_bar_tempo():
    for item in osc_map:
        if item['name'] != 'Song_Tempo':
            continue
        if not track_enabled_state.get(item['track'], True):
            continue

        s = item['slot']
        norm_val = float(np.mean(current_scene[s, :]))
        real_bpm = round(scale_to_param_range(norm_val, item), 2)

        if last_values[s] >= 0 and not force_new_flag:
            real_bpm = float(np.clip(real_bpm, last_values[s] - 2.0, last_values[s] + 2.0))

        if abs(real_bpm - last_values[s]) >= 0.05:
            send_and_log_osc(item['name'], item['osc_address'], [real_bpm])
            last_values[s] = real_bpm

def send_scene_knobs(step_idx, force_send=False):
    for item in osc_map:
        if item['name'] == 'Song_Tempo' or not item.get('valid_param', True):
            continue
        if not track_enabled_state.get(item['track'], True):
            continue

        s = item['slot']
        norm_val = float(current_scene[s, step_idx])
        real_val = scale_to_param_range(norm_val, item)
        p_span = max(abs(item['range'][1] - item['range'][0]), 1e-6)

        if force_send or abs(real_val - last_values[s]) >= (0.005 * p_span):
            payload = list(item['osc_args_prefix']) + [real_val]
            send_and_log_osc(item['name'], item['osc_address'], payload)
            last_values[s] = real_val

def osc_worker():
    global current_scene, force_new_flag, revert_flag
    step_idx = 0
    bar_counter = 0

    sync_live_parameter_ranges()

    try:
        in_ports = [p for p in mido.get_input_names() if p.startswith('Ableton_Clock_Out')]
        if not in_ports:
            raise OSError('Порт Ableton_Clock_Out не найден в loopMIDI')
        inport = mido.open_input(in_ports[0])
    except OSError as e:
        status_var.set(f'Ошибка синхронизации: {e}')
        return

    with inport:
        for msg in inport:
            if msg.type == 'start':
                with state_lock:
                    step_idx = 0
                    bar_counter = 0
                    current_scene = model.generate_scene(num_channels, steps, creativity=creativity_val, jump=True)
                    history.append(current_scene.copy())
                    send_bar_tempo()
                    send_scene_knobs(0, force_send=True)
                valid_cnt = sum(1 for it in osc_map if it.get('valid_param', True))
                status_var.set(f'▶ OSC Активно ({valid_cnt} активных из {active_slots} -> {OSC_IP}:{OSC_SEND_PORT})')

            elif msg.type == 'stop':
                status_var.set('⏸ Остановлено (ожидание Play)')

            elif msg.type == 'clock':
                with state_lock:
                    pattern_updated_now = False

                    if force_new_flag:
                        current_scene = model.generate_scene(
                            num_channels, steps, creativity=creativity_val, prev_end=None, blend_steps=0, jump=True
                        )
                        history.append(current_scene.copy())
                        bar_counter = 0
                        send_bar_tempo()
                        force_new_flag = False
                        pattern_updated_now = True

                    if revert_flag:
                        revert_flag = False
                        if len(history) > 1:
                            history.pop()
                            current_scene = history[-1].copy()
                            bar_counter = 0
                            send_bar_tempo()
                            pattern_updated_now = True

                    if stepped_mode:
                        if pattern_updated_now:
                            send_scene_knobs(0, force_send=True)
                    else:
                        if step_idx == 0 and not pattern_updated_now:
                            send_bar_tempo()

                        if step_idx % SEND_EVERY_N_TICKS == 0:
                            send_scene_knobs(step_idx, force_send=(step_idx == 0))

                    step_idx += 1
                    if step_idx >= 96:
                        step_idx = 0
                        bar_counter += 1
                        if bar_counter >= bars_interval:
                            bar_counter = 0
                            prev_norm = np.zeros(num_channels, dtype=np.float32)
                            for item in osc_map:
                                idx = item['slot']
                                p_min, p_max = item['range']
                                if last_values[idx] >= -5.0 and p_max > p_min:
                                    prev_norm[idx] = np.clip((last_values[idx] - p_min) / (p_max - p_min), 0.0, 1.0)
                                else:
                                    prev_norm[idx] = current_scene[idx, -1]

                            b_steps = 0 if stepped_mode else 24
                            current_scene = model.generate_scene(
                                num_channels, steps, creativity=creativity_val,
                                prev_end=prev_norm, blend_steps=b_steps, jump=False
                            )
                            history.append(current_scene.copy())

                            if stepped_mode:
                                send_bar_tempo()
                                send_scene_knobs(0, force_send=True)

def trigger_mutate():
    global force_new_flag
    with state_lock:
        force_new_flag = True
    status_var.set('⚡ Резкая смена паттерна!')

def trigger_revert():
    global revert_flag
    with state_lock:
        revert_flag = True
    status_var.set(f'⏪ Откат назад (в истории: {max(0, len(history) - 1)})')

def on_speed_change(val):
    global bars_interval
    bars_interval = int(val)
    beats = bars_interval * 4
    speed_label_var.set(f'Смена паттерна: каждые {bars_interval} такт(а/ов) ({beats} уд. бочки)')

def on_creativity_change(val):
    global creativity_val
    creativity_val = float(val)

def on_stepped_toggle():
    global stepped_mode
    with state_lock:
        stepped_mode = stepped_var.get()

root = tk.Tk()
root.title(f'AI {active_slots}-OSC Performer + Monitor')
root.attributes('-topmost', True)
root.configure(bg='#1e1e1e')

btn_new = tk.Button(
    root, text='⚡ РЕЗКАЯ СМЕНА ПАТТЕРНА (Space / 1)',
    command=trigger_mutate, bg='#d9534f', fg='white',
    font=('Segoe UI', 10, 'bold'), height=2, relief='flat'
)
btn_new.pack(fill='x', padx=15, pady=(12, 5))

btn_prev = tk.Button(
    root, text='⏪ ОТКАТ НА ПРЕДЫДУЩИЙ (Z / 2)',
    command=trigger_revert, bg='#337ab7', fg='white',
    font=('Segoe UI', 10, 'bold'), height=2, relief='flat'
)
btn_prev.pack(fill='x', padx=15, pady=5)

speed_label_var = tk.StringVar(value='Смена паттерна: каждые 4 такт(а/ов) (16 уд. бочки)')
tk.Label(root, textvariable=speed_label_var, bg='#1e1e1e', fg='#cccccc', font=('Segoe UI', 9)).pack(pady=(6, 0))

speed_slider = tk.Scale(
    root, from_=1, to=64, resolution=1, orient='horizontal', command=on_speed_change,
    bg='#1e1e1e', fg='white', highlightthickness=0, troughcolor='#333333'
)
speed_slider.set(4)
speed_slider.pack(fill='x', padx=15)

stepped_var = tk.BooleanVar(value=False)
tk.Checkbutton(
    root, text='Ступенчато: менять ручки только раз в N тактов (без движения внутри такта)',
    variable=stepped_var, command=on_stepped_toggle,
    bg='#1e1e1e', fg='#ffcc80', selectcolor='#2b2b2b',
    activebackground='#1e1e1e', activeforeground='white',
    font=('Segoe UI', 9)
).pack(anchor='w', padx=15, pady=(4, 2))

tk.Label(root, text='Безумие генерации (Creativity)', bg='#1e1e1e', fg='#cccccc', font=('Segoe UI', 9)).pack(pady=(4, 0))
creat_slider = tk.Scale(
    root, from_=0.4, to=2.0, resolution=0.1, orient='horizontal', command=on_creativity_change,
    bg='#1e1e1e', fg='white', highlightthickness=0, troughcolor='#333333'
)
creat_slider.set(1.0)
creat_slider.pack(fill='x', padx=15)

tracks_frame = tk.LabelFrame(
    root, text=' Активные дорожки для ИИ ', bg='#1e1e1e', fg='#aaaaaa',
    font=('Segoe UI', 9, 'bold'), padx=8, pady=6
)
tracks_frame.pack(fill='x', padx=15, pady=(8, 4))

track_vars = {}

def sync_track_states():
    for t_name, var in track_vars.items():
        track_enabled_state[t_name] = var.get()

def set_all_tracks(state):
    for var in track_vars.values():
        var.set(state)
    sync_track_states()

ctrl_row = tk.Frame(tracks_frame, bg='#1e1e1e')
ctrl_row.pack(fill='x', pady=(0, 4))
tk.Button(
    ctrl_row, text='✓ Выбрать все', command=lambda: set_all_tracks(True),
    bg='#333333', fg='#dddddd', font=('Segoe UI', 8), relief='flat', padx=6
).pack(side='left', padx=(0, 5))
tk.Button(
    ctrl_row, text='✕ Снять все', command=lambda: set_all_tracks(False),
    bg='#333333', fg='#dddddd', font=('Segoe UI', 8), relief='flat', padx=6
).pack(side='left')

grid_frame = tk.Frame(tracks_frame, bg='#1e1e1e')
grid_frame.pack(fill='x')

for idx, t_name in enumerate(track_names):
    var = tk.BooleanVar(value=True)
    track_vars[t_name] = var
    cb = tk.Checkbutton(
        grid_frame, text=t_name, variable=var, command=sync_track_states,
        bg='#1e1e1e', fg='white', selectcolor='#2b2b2b',
        activebackground='#1e1e1e', activeforeground='white',
        font=('Segoe UI', 9), anchor='w'
    )
    cb.grid(row=idx // 2, column=idx % 2, sticky='w', padx=4, pady=1)

grid_frame.columnconfigure(0, weight=1)
grid_frame.columnconfigure(1, weight=1)

monitor_frame = tk.LabelFrame(
    root, text=f' Живой монитор OSC ({OSC_IP}:{OSC_SEND_PORT}) ', bg='#1e1e1e', fg='#aaaaaa',
    font=('Segoe UI', 9, 'bold'), padx=8, pady=6
)
monitor_frame.pack(fill='both', expand=True, padx=15, pady=(6, 4))

mon_top = tk.Frame(monitor_frame, bg='#1e1e1e')
mon_top.pack(fill='x', pady=(0, 4))

rate_var = tk.StringVar(value='Отправлено: 0 (0 пак/сек)')
tk.Label(mon_top, textvariable=rate_var, bg='#1e1e1e', fg='#90caf9', font=('Segoe UI', 8, 'bold')).pack(side='left')

pause_log_var = tk.BooleanVar(value=False)
tk.Checkbutton(
    mon_top, text='Пауза лога', variable=pause_log_var,
    bg='#1e1e1e', fg='#cccccc', selectcolor='#2b2b2b',
    activebackground='#1e1e1e', activeforeground='white',
    font=('Segoe UI', 8)
).pack(side='right')

def clear_monitor():
    with log_lock:
        osc_log_buffer.clear()
    log_text.config(state='normal')
    log_text.delete('1.0', tk.END)
    log_text.config(state='disabled')

tk.Button(
    mon_top, text='Очистить', command=clear_monitor,
    bg='#333333', fg='#dddddd', font=('Segoe UI', 8), relief='flat', padx=6
).pack(side='right', padx=(0, 6))

log_text = tk.Text(
    monitor_frame, height=10, width=62, bg='#121212', fg='#a5d6a7',
    font=('Consolas', 8), relief='flat', state='disabled', wrap='none'
)
log_text.pack(fill='both', expand=True)

last_rate_time = time.time()

def refresh_monitor_ui():
    global packets_sent_window, last_rate_time
    now = time.time()
    dt = now - last_rate_time
    if dt >= 1.0:
        pps = int(round(packets_sent_window / dt))
        with log_lock:
            total = packets_sent_total
            packets_sent_window = 0
        rate_var.set(f'Отправлено: {total} ({pps} пак/сек)')
        last_rate_time = now

    if not pause_log_var.get():
        with log_lock:
            snapshot = '\n'.join(osc_log_buffer)
        log_text.config(state='normal')
        log_text.delete('1.0', tk.END)
        log_text.insert('1.0', snapshot)
        log_text.see(tk.END)
        log_text.config(state='disabled')

    root.after(100, refresh_monitor_ui)

status_var = tk.StringVar(value=f'Загружено {active_slots} OSC-параметров. Ожидание Play...')
tk.Label(root, textvariable=status_var, bg='#1e1e1e', fg='#5cb85c', font=('Segoe UI', 9)).pack(pady=(4, 10))

root.bind('<space>', lambda e: trigger_mutate())
root.bind('1', lambda e: trigger_mutate())
root.bind('z', lambda e: trigger_revert())
root.bind('2', lambda e: trigger_revert())

threading.Thread(target=osc_worker, daemon=True).start()
root.after(100, refresh_monitor_ui)
root.mainloop()
