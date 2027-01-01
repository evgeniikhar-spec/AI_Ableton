import gc
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(2)

DATA_FILE = 'scenes_osc.json'
MODEL_OUT = 'multi_cc_vae.pth'

print(f'Загрузка {DATA_FILE}...', flush=True)
with open(DATA_FILE, 'r', encoding='utf-8') as f:
    raw = json.load(f)

if len(raw) == 0:
    raise ValueError(f'Файл {DATA_FILE} пуст!')

# Очищаем возможные NaN/Inf и обрезаем значения строго в [0.0 .. 1.0]
arr = np.array(raw, dtype=np.float32)[:, :, ::4]
arr = np.nan_to_num(arr, nan=0.5, posinf=1.0, neginf=0.0)
data = np.clip(arr, 0.0, 1.0)
del raw, arr
gc.collect()

num_channels = data.shape[1]
steps = data.shape[2]  # 24 шага на такт
flat_dim = num_channels * steps

print(f'Сцен: {len(data)} | Каналов: {num_channels} | Шагов: {steps}', flush=True)

loader = DataLoader(TensorDataset(torch.tensor(data.reshape(len(data), flat_dim))), batch_size=64, shuffle=True)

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

    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        # Ограничиваем logvar, чтобы torch.exp не уходил в бесконечность (Inf/NaN)
        logvar = torch.clamp(self.fc_logvar(h), -10.0, 10.0)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        return self.decoder(z), mu, logvar

def loss_fn(recon, x, mu, logvar):
    recon_loss = nn.functional.mse_loss(recon, x, reduction='sum')
    kld = -0.05 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kld

if __name__ == '__main__':
    t0 = time.time()
    model = FastKnobVAE(flat_dim=flat_dim, latent_dim=24)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)

    for epoch in range(150):
        total = 0.0
        for (batch,) in loader:
            opt.zero_grad()
            recon, mu, logvar = model(batch)
            loss = loss_fn(recon, batch, mu, logvar)
            if not torch.isfinite(loss):
                raise RuntimeError('Ошибка обучения ушла в NaN! Проверьте входные данные scenes_osc.json.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f'Эпоха {epoch + 1}/150 ({time.time() - t0:.1f}с) | Ошибка: {total / len(data):.4f}', flush=True)

    torch.save({
        'state_dict': model.state_dict(),
        'num_channels': num_channels,
        'steps': steps
    }, MODEL_OUT)
    print(f'Готово за {time.time() - t0:.1f} сек! Сохранено в {MODEL_OUT}', flush=True)
