import gzip
import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox
import xml.etree.ElementTree as ET
import numpy as np

BPM_MIN = 60.0
BPM_MAX = 240.0
DEFAULT_MAX_CHANNELS = 119
DEFAULT_MIN_MOVEMENT_PCT = 4.0
DEFAULT_MIN_POINTS = 3

def ask_settings_and_files():
    """Окно настроек фильтрации, границ лупа и лимита слотов + выбор .als файлов."""
    result = {
        'max_channels': DEFAULT_MAX_CHANNELS,
        'min_movement_norm': DEFAULT_MIN_MOVEMENT_PCT / 100.0,
        'min_points': DEFAULT_MIN_POINTS,
        'keep_static_mapped': False,
        'only_inside_loop': True,
        'files': []
    }

    root = tk.Tk()
    root.title('Настройки парсинга Ableton -> OSC')
    root.configure(bg='#1e1e1e')
    root.attributes('-topmost', True)
    root.resizable(False, False)

    w, h = 450, 390
    x = (root.winfo_screenwidth() - w) // 2
    y = (root.winfo_screenheight() - h) // 2
    root.geometry(f'{w}x{h}+{x}+{y}')

    # 1. Лимит слотов
    tk.Label(
        root, text='1. Максимальное количество слотов:',
        bg='#1e1e1e', fg='white', font=('Segoe UI', 10, 'bold')
    ).pack(anchor='w', padx=20, pady=(14, 4))

    row_slots = tk.Frame(root, bg='#1e1e1e')
    row_slots.pack(fill='x', padx=20)

    slots_var = tk.StringVar(value=str(DEFAULT_MAX_CHANNELS))
    slots_entry = tk.Entry(
        row_slots, textvariable=slots_var, justify='center',
        bg='#2b2b2b', fg='white', insertbackground='white',
        disabledbackground='#1a1a1a', disabledforeground='#666666',
        font=('Segoe UI', 10), relief='flat', width=10
    )
    slots_entry.pack(side='left')

    unlimited_var = tk.BooleanVar(value=True)
    slots_entry.config(state='disabled')

    def toggle_unlimited():
        slots_entry.config(state='disabled' if unlimited_var.get() else 'normal')

    tk.Checkbutton(
        row_slots, text='Без ограничения',
        variable=unlimited_var, command=toggle_unlimited,
        bg='#1e1e1e', fg='#cccccc', selectcolor='#2b2b2b',
        activebackground='#1e1e1e', activeforeground='white',
        font=('Segoe UI', 9)
    ).pack(side='left', padx=10)

    # 2. Фильтр прямых линий и диапазона
    tk.Label(
        root, text='2. Фильтр прямых линий и области захвата:',
        bg='#1e1e1e', fg='white', font=('Segoe UI', 10, 'bold')
    ).pack(anchor='w', padx=20, pady=(14, 4))

    row_move = tk.Frame(root, bg='#1e1e1e')
    row_move.pack(fill='x', padx=20, pady=2)
    tk.Label(
        row_move, text='Мин. ход ручки (% от диапазона, 0 = брать прямые):',
        bg='#1e1e1e', fg='#cccccc', font=('Segoe UI', 9)
    ).pack(side='left')
    move_var = tk.StringVar(value=str(DEFAULT_MIN_MOVEMENT_PCT))
    tk.Entry(
        row_move, textvariable=move_var, justify='center',
        bg='#2b2b2b', fg='white', insertbackground='white',
        font=('Segoe UI', 10), relief='flat', width=7
    ).pack(side='right')

    row_pts = tk.Frame(root, bg='#1e1e1e')
    row_pts.pack(fill='x', padx=20, pady=2)
    tk.Label(
        row_pts, text='Минимум точек излома в кривой:',
        bg='#1e1e1e', fg='#cccccc', font=('Segoe UI', 9)
    ).pack(side='left')
    pts_var = tk.StringVar(value=str(DEFAULT_MIN_POINTS))
    tk.Entry(
        row_pts, textvariable=pts_var, justify='center',
        bg='#2b2b2b', fg='white', insertbackground='white',
        font=('Segoe UI', 10), relief='flat', width=7
    ).pack(side='right')

    only_loop_var = tk.BooleanVar(value=True)
    tk.Checkbutton(
        root, text='Брать автоматизацию только внутри скобы Loop проекта',
        variable=only_loop_var,
        bg='#1e1e1e', fg='#a5d6a7', selectcolor='#2b2b2b',
        activebackground='#1e1e1e', activeforeground='white',
        font=('Segoe UI', 9, 'bold')
    ).pack(anchor='w', padx=20, pady=(8, 2))

    keep_mapped_var = tk.BooleanVar(value=False)
    tk.Checkbutton(
        root, text='Всё равно брать замапленные (<KeyMidi>) даже если линия прямая',
        variable=keep_mapped_var,
        bg='#1e1e1e', fg='#90caf9', selectcolor='#2b2b2b',
        activebackground='#1e1e1e', activeforeground='white',
        font=('Segoe UI', 9)
    ).pack(anchor='w', padx=20, pady=(2, 14))

    def on_proceed():
        if unlimited_var.get():
            result['max_channels'] = None
        else:
            try:
                val = int(slots_var.get().strip())
                if val < 1:
                    raise ValueError
                result['max_channels'] = val
            except ValueError:
                messagebox.showerror('Ошибка', 'Количество слотов должно быть целым числом >= 1.', parent=root)
                return

        try:
            mv = float(move_var.get().strip().replace(',', '.'))
            if mv < 0.0 or mv > 100.0:
                raise ValueError
            result['min_movement_norm'] = mv / 100.0
        except ValueError:
            messagebox.showerror('Ошибка', 'Минимальный ход ручки должен быть от 0 до 100%.', parent=root)
            return

        try:
            mp = int(pts_var.get().strip())
            if mp < 1:
                raise ValueError
            result['min_points'] = mp
        except ValueError:
            messagebox.showerror('Ошибка', 'Минимум точек должен быть целым числом >= 1.', parent=root)
            return

        result['keep_static_mapped'] = keep_mapped_var.get()
        result['only_inside_loop'] = only_loop_var.get()

        files = filedialog.askopenfilenames(
            parent=root,
            title='Выберите один или несколько проектов Ableton (.als)',
            filetypes=[('Ableton Live Set', '*.als'), ('Все файлы', '*.*')]
        )
        result['files'] = list(files)
        root.destroy()

    tk.Button(
        root, text='Далее -> Выбрать .als файлы (Этап 1)',
        command=on_proceed, bg='#2e7d32', fg='white',
        font=('Segoe UI', 10, 'bold'), relief='flat', padx=16, pady=7
    ).pack(pady=(4, 10))

    root.bind('<Return>', lambda e: on_proceed())
    root.mainloop()
    return result

def ask_continue_stage2(total_slots, mapped_count, active_curves_count, total_scenes_est, map_path):
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    msg = (
        f'Этап 1 завершён!\n'
        f'Файл со слотами сохранён:\n{map_path}\n\n'
        f'• Всего отобрано слотов: {total_slots}\n'
        f'• Из них с MIDI-маппингом (<KeyMidi>): {mapped_count}\n'
        f'• С живой автоматизацией (движущиеся): {active_curves_count}\n'
        f'• Ожидаемое количество сцен (тактов): {total_scenes_est}\n\n'
        f'Продолжить Этап 2 (извлечение и сохранение сцен в scenes_osc.json)?'
    )
    answer = messagebox.askyesno('Этап 1 завершён — Продолжить извлечение сцен?', msg, parent=root)
    root.destroy()
    return answer

def get_project_loop_bounds(root):
    """Извлекает начало и длину лупа (в битах) из тега <Transport> в .als."""
    transport = root.find('.//Transport')
    if transport is not None:
        ls = transport.find('LoopStart')
        ll = transport.find('LoopLength')
        if ls is not None and ll is not None:
            try:
                start_beat = float(ls.get('Value'))
                length_beats = float(ll.get('Value'))
                if length_beats > 0:
                    return start_beat, start_beat + length_beats
            except (TypeError, ValueError):
                pass
    return None, None

def slice_points_to_window(pts, win_start, win_end):
    """Оставляет точки внутри [win_start, win_end], добавляя граничные значения через интерполяцию."""
    if win_start is None or win_end is None or not pts:
        return pts

    times, values = zip(*pts)
    inside = [(t, v) for t, v in pts if win_start <= t <= win_end]

    # Добавляем точные значения на левой и правой границах лупа, чтобы кривая не обрывалась
    v_start = float(np.interp(win_start, times, values))
    v_end = float(np.interp(win_end, times, values))

    result = [(win_start, v_start)] + inside + [(win_end, v_end)]
    # Убираем дубликаты по времени
    dedup = {}
    for t, v in result:
        dedup[round(t, 6)] = (t, v)
    return [dedup[k] for k in sorted(dedup.keys())]

def get_elem_name(elem):
    if elem.tag.startswith('MacroControls.'):
        disp = elem.find('MacroDisplayName')
        if disp is not None and disp.get('Value'):
            return disp.get('Value')
        return elem.tag

    p_name = elem.find('ParameterName')
    if p_name is not None and p_name.get('Value'):
        return p_name.get('Value')

    name_block = elem.find('Name')
    if name_block is not None:
        user = name_block.find('UserName')
        eff = name_block.find('EffectiveName')
        if user is not None and user.get('Value'):
            return user.get('Value')
        if eff is not None and eff.get('Value'):
            return eff.get('Value')
        if name_block.get('Value'):
            return name_block.get('Value')

    if elem.tag in ('PluginDevice', 'AuPluginDevice'):
        plug_name = elem.find('.//PlugName')
        if plug_name is not None and plug_name.get('Value'):
            return plug_name.get('Value')

    return None

def build_track_map(root):
    tracks_parent = root.find('.//Tracks')
    track_indices = {}
    if tracks_parent is not None:
        for idx, tr in enumerate(list(tracks_parent)):
            track_indices[tr] = idx
    master = root.find('.//MasterTrack')
    if master is not None:
        track_indices[master] = -1
    return track_indices

def build_osc_address_and_path(param_elem, parent_map, track_indices):
    parts = []
    curr = param_elem

    first_name = get_elem_name(curr)
    if first_name:
        parts.append(first_name)
    elif curr.tag == 'ParameterValue':
        parent = parent_map.get(curr)
        if parent is not None:
            p_n = get_elem_name(parent)
            parts.append(p_n if p_n else parent.tag)
    else:
        parts.append(curr.tag)

    device_elem = None
    track_elem = None

    curr = parent_map.get(curr)
    while curr is not None:
        tag = curr.tag
        if (
            tag in ('PluginDevice', 'AuPluginDevice', 'MxDeviceAudioEffect', 'MxDeviceInstrument')
            or tag.endswith('Device')
            or 'Rack' in tag
            or tag in ('Arpeggiator', 'AutoFilter', 'Operator', 'Wavetable', 'Eq8', 'Delay', 'Reverb', 'Compressor2', 'Saturator')
        ):
            if device_elem is None:
                device_elem = curr
            dev_name = get_elem_name(curr)
            if dev_name and (not parts or parts[-1] != dev_name):
                parts.append(dev_name)
            elif not dev_name and tag not in ('PluginDevice', 'AuPluginDevice'):
                parts.append(tag)

        if tag in ('MidiTrack', 'AudioTrack', 'GroupTrack', 'ReturnTrack', 'MasterTrack', 'MainTrack'):
            track_elem = curr
            track_name = get_elem_name(curr)
            parts.append(track_name if track_name else tag)
            break

        curr = parent_map.get(curr)

    parts.reverse()
    full_path = ' -> '.join(parts)

    track_id = track_indices.get(track_elem, 0)
    device_id = 0
    param_id = 0

    if track_elem is not None and device_elem is not None:
        devices_container = track_elem.find('.//Devices')
        if devices_container is not None:
            dev_list = list(devices_container)
            if device_elem in dev_list:
                device_id = dev_list.index(device_elem)

    if device_elem is not None:
        param_list = device_elem.find('.//ParameterList')
        if param_list is not None:
            for p_idx, p_node in enumerate(list(param_list)):
                if param_elem in p_node.iter() or p_node == param_elem:
                    p_id_tag = p_node.find('ParameterId')
                    param_id = int(p_id_tag.get('Value')) if p_id_tag is not None else p_idx
                    break
        else:
            auto_targets = [
                parent_map.get(at) for at in device_elem.findall('.//AutomationTarget')
                if parent_map.get(at) is not None
            ]
            if param_elem in auto_targets:
                param_id = auto_targets.index(param_elem) + 1

    return full_path, track_id, device_id, param_id

def has_midi_mapping(param_elem):
    return param_elem.find('KeyMidi') is not None

def get_static_value(param_elem):
    manual = param_elem.find('Manual')
    if manual is not None and manual.get('Value') is not None:
        try:
            return float(manual.get('Value'))
        except ValueError:
            pass
    val = param_elem.get('Value')
    if val is not None:
        try:
            return float(val)
        except ValueError:
            pass
    return None

def scan_als_stage1(als_path, global_map, cfg, bars_per_pattern=1, steps_per_beat=24):
    beats_per_pattern = bars_per_pattern * 4.0
    total_steps = int(beats_per_pattern * steps_per_beat)
    max_channels = cfg['max_channels']
    min_move = cfg['min_movement_norm']
    min_pts = cfg['min_points']
    keep_static_mapped = cfg['keep_static_mapped']
    only_inside_loop = cfg['only_inside_loop']

    with gzip.open(als_path, 'rb') as f:
        root = ET.fromstring(f.read())

    parent_map = {child: parent for parent in root.iter() for child in parent}
    track_indices = build_track_map(root)

    loop_start, loop_end = (None, None)
    if only_inside_loop:
        loop_start, loop_end = get_project_loop_bounds(root)

    envelopes = {}
    for env in root.findall('.//AutomationEnvelope'):
        target = env.find('.//PointeeId')
        if target is None:
            continue
        events = env.findall('.//FloatEvent')
        points = [
            (float(e.get('Time')), float(e.get('Value')))
            for e in events
            if float(e.get('Time')) >= 0
        ]
        if points:
            envelopes[target.get('Value')] = points

    def get_or_create_slot(key_str, short_name, full_path, p_range, osc_info, is_mapped, is_moving):
        if key_str not in global_map:
            if max_channels is not None and len(global_map) >= max_channels:
                return None
            slot_idx = len(global_map)
            global_map[key_str] = {
                'slot': slot_idx,
                'name': short_name,
                'path': full_path,
                'range': p_range,
                'osc_address': osc_info['address'],
                'osc_args_prefix': osc_info['args'],
                'midi_mapped': is_mapped,
                'has_movement': is_moving
            }
        else:
            if is_moving:
                global_map[key_str]['has_movement'] = True
        return global_map[key_str]

    mapped_tracks = {}
    max_time = 0.0
    path_occurrence_counter = {}

    # 1. Темп
    tempo_elem = root.find('.//Tempo')
    if tempo_elem is not None:
        t_target = tempo_elem.find('AutomationTarget')
        t_id = t_target.get('Id') if t_target is not None else None
        tempo_mapped = has_midi_mapping(tempo_elem)
        pts = envelopes.get(t_id, [])

        if not pts and tempo_mapped and keep_static_mapped:
            static_bpm = get_static_value(tempo_elem)
            if static_bpm is not None:
                pts = [(0.0, static_bpm)]

        if pts:
            if loop_start is not None and loop_end is not None:
                raw_inside_cnt = sum(1 for t, _ in pts if loop_start <= t <= loop_end)
                pts_win = slice_points_to_window(pts, loop_start, loop_end)
            else:
                raw_inside_cnt = len(pts)
                pts_win = pts

            norm_pts = [
                (t, float(np.clip((bpm - BPM_MIN) / (BPM_MAX - BPM_MIN), 0.0, 1.0)))
                for t, bpm in pts_win
            ]
            norm_vals = [p[1] for p in norm_pts]
            span = max(norm_vals) - min(norm_vals)
            is_moving = (raw_inside_cnt >= min_pts) and (span >= min_move if min_move > 0 else span > 0)

            if is_moving or (tempo_mapped and keep_static_mapped):
                slot_info = get_or_create_slot(
                    key_str='system_tempo',
                    short_name='Song_Tempo',
                    full_path='Master -> Song Tempo',
                    p_range=[BPM_MIN, BPM_MAX],
                    osc_info={'address': '/live/song/set/tempo', 'args': []},
                    is_mapped=tempo_mapped,
                    is_moving=is_moving
                )
                if slot_info is not None:
                    mapped_tracks[slot_info['slot']] = norm_pts
                    max_time = max(max_time, max(p[0] for p in norm_pts))

    # 2. Остальные параметры
    for auto_target in root.findall('.//AutomationTarget'):
        t_id = auto_target.get('Id')
        param_elem = parent_map.get(auto_target)
        if param_elem is None or param_elem.tag == 'Tempo':
            continue

        if param_elem.tag in ('Speaker', 'CrossFade', 'Pan', 'Volume'):
            continue

        is_mapped = has_midi_mapping(param_elem)
        pts = envelopes.get(t_id, [])

        if not pts and is_mapped and keep_static_mapped:
            static_v = get_static_value(param_elem)
            if static_v is not None:
                pts = [(0.0, static_v)]

        if not pts:
            continue

        raw_vals_all = [p[1] for p in pts]
        r_min, r_max = min(raw_vals_all), max(raw_vals_all)

        min_tag = param_elem.find('.//Min')
        max_tag = param_elem.find('.//Max')

        if min_tag is not None and max_tag is not None:
            p_min = float(min_tag.get('Value'))
            p_max = float(max_tag.get('Value'))
        elif 0.0 <= r_min and r_max <= 1.0:
            p_min, p_max = 0.0, 1.0
        else:
            p_min, p_max = 0.0, 127.0

        if p_max == p_min:
            continue

        if loop_start is not None and loop_end is not None:
            raw_inside_cnt = sum(1 for t, _ in pts if loop_start <= t <= loop_end)
            pts_win = slice_points_to_window(pts, loop_start, loop_end)
        else:
            raw_inside_cnt = len(pts)
            pts_win = pts

        norm_pts = [
            (t, float(np.clip((v - p_min) / (p_max - p_min), 0.0, 1.0)))
            for t, v in pts_win
        ]
        norm_vals = [p[1] for p in norm_pts]
        span = max(norm_vals) - min(norm_vals)

        passes_points = raw_inside_cnt >= min_pts
        passes_movement = (span >= min_move) if min_move > 0 else True
        is_moving = passes_points and (span > 0) and passes_movement

        if not (passes_points and passes_movement):
            if not (is_mapped and keep_static_mapped):
                continue

        full_path, track_id, device_id, param_id = build_osc_address_and_path(
            param_elem, parent_map, track_indices
        )
        short_name = full_path.split(' -> ')[-1]

        occ = path_occurrence_counter.get(full_path, 0) + 1
        path_occurrence_counter[full_path] = occ
        unique_key = full_path if occ == 1 else f'{full_path} [#{occ}]'

        slot_info = get_or_create_slot(
            key_str=unique_key,
            short_name=short_name,
            full_path=unique_key,
            p_range=[round(p_min, 4), round(p_max, 4)],
            osc_info={
                'address': '/live/device/set/parameter/value',
                'args': [track_id, device_id, param_id]
            },
            is_mapped=is_mapped,
            is_moving=is_moving
        )
        if slot_info is None:
            print(f'   ! Достигнут лимит слотов ({max_channels}), остальные параметры пропущены.')
            break

        mapped_tracks[slot_info['slot']] = norm_pts
        max_time = max(max_time, max(p[0] for p in norm_pts))

    # Определяем границы нарезки: либо строго скоба Loop, либо с 0 до max_time
    if loop_start is not None and loop_end is not None:
        slice_start = loop_start
        slice_end = loop_end
    else:
        slice_start = 0.0
        slice_end = max_time

    span_beats = max(0.0, slice_end - slice_start)
    num_chunks = int(span_beats // beats_per_pattern) if (span_beats >= beats_per_pattern and mapped_tracks) else 0

    return {
        'file_name': os.path.basename(als_path),
        'mapped_tracks': mapped_tracks,
        'slice_start': slice_start,
        'num_chunks': num_chunks,
        'beats_per_pattern': beats_per_pattern,
        'total_steps': total_steps,
        'loop_used': (loop_start is not None and loop_end is not None),
        'loop_bars': (round(loop_start / 4.0, 2), round(loop_end / 4.0, 2)) if loop_start is not None else None
    }

def build_scenes_stage2(parsed_projects, final_channels):
    all_scenes = []
    for proj in parsed_projects:
        num_chunks = proj['num_chunks']
        if num_chunks <= 0:
            continue
        slice_start = proj['slice_start']
        beats_per_pattern = proj['beats_per_pattern']
        total_steps = proj['total_steps']
        mapped_tracks = proj['mapped_tracks']

        for i in range(num_chunks):
            start_beat = slice_start + i * beats_per_pattern
            end_beat = start_beat + beats_per_pattern
            grid = np.linspace(start_beat, end_beat, total_steps, endpoint=False)

            scene = np.full((final_channels, total_steps), 0.5, dtype=np.float32)
            for slot_idx, pts in mapped_tracks.items():
                if slot_idx < final_channels:
                    times, values = zip(*pts)
                    interp = np.interp(grid, times, values)
                    scene[slot_idx] = np.round(np.clip(interp, 0.0, 1.0), 4)
            all_scenes.append(scene.tolist())
    return all_scenes

if __name__ == '__main__':
    cfg = ask_settings_and_files()
    projects = cfg['files']

    if not projects:
        print('Файлы не выбраны. Выход.')
        raise SystemExit(0)

    print('=== ЭТАП 1: Сканирование параметров и формирование карты слотов ===')
    global_map = {}
    parsed_projects = []

    for p in projects:
        try:
            proj_data = scan_als_stage1(p, global_map, cfg)
            parsed_projects.append(proj_data)
            loop_info = f" | Loop такты: {proj_data['loop_bars'][0]}..{proj_data['loop_bars'][1]}" if proj_data['loop_used'] else ''
            print(f"{proj_data['file_name']}: слотов — {len(global_map)} | тактов — {proj_data['num_chunks']}{loop_info}")
        except Exception as e:
            print(f'Ошибка при сканировании {os.path.basename(p)}: {e}')

    script_dir = os.path.dirname(os.path.abspath(__file__))
    map_out = os.path.join(script_dir, 'osc_map.json')

    sorted_map = sorted(global_map.values(), key=lambda x: x['slot'])
    with open(map_out, 'w', encoding='utf-8') as f:
        json.dump(sorted_map, f, ensure_ascii=False, indent=2)

    total_slots = len(sorted_map)
    mapped_cnt = sum(1 for item in sorted_map if item['midi_mapped'])
    moving_cnt = sum(1 for item in sorted_map if item['has_movement'])
    total_scenes_est = sum(p['num_chunks'] for p in parsed_projects)

    print(f'\n[Этап 1 завершён] Файл со слотами сохранён: {map_out}')
    print(f'Найдено слотов: {total_slots} (с <KeyMidi>: {mapped_cnt}, движущихся: {moving_cnt}) | Сцен: {total_scenes_est}')

    if total_slots == 0 or total_scenes_est == 0:
        print('Нет данных для извлечения сцен. Завершение работы.')
        raise SystemExit(0)

    if not ask_continue_stage2(total_slots, mapped_cnt, moving_cnt, total_scenes_est, map_out):
        print('Извлечение сцен отменено пользователем (osc_map.json сохранён).')
        raise SystemExit(0)

    print('\n=== ЭТАП 2: Извлечение и запись сцен в scenes_osc.json ===')
    final_channels = cfg['max_channels'] if cfg['max_channels'] is not None else total_slots
    all_scenes = build_scenes_stage2(parsed_projects, final_channels)

    scenes_out = os.path.join(script_dir, 'scenes_osc.json')
    with open(scenes_out, 'w', encoding='utf-8') as f:
        json.dump(all_scenes, f)

    print(f'Готово! Сохранено сцен: {len(all_scenes)} (размерность [{final_channels} x 96]) в {scenes_out}')
