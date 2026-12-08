"""
Red neuronal (perceptrón multicapa) en PyTorch, entrenada en la GPU si hay una.

Es la misma red que modelado.RedNeuronal (scikit-learn): variables
estandarizadas, capas ocultas con ReLU, penalización L2 y promedio de varias
semillas. Cambia el motor: scikit-learn solo usa la CPU, PyTorch puede usar
CUDA (por ejemplo, una RTX 3070 Ti). Si no hay GPU, o si PyTorch se instaló sin
CUDA, entrena en la CPU con el mismo código.

Instalación de PyTorch con CUDA (Windows, controlador NVIDIA reciente):
    pip install torch --index-url https://download.pytorch.org/whl/cu128

La penalización L2 se aplica como weight_decay de Adam, así que su escala no es
la del alpha de scikit-learn (allí se divide por el número de filas); por eso
tiene su propia grilla (GRILLA_MLP_GPU en modelado.py).
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

try:
    import torch
    from torch import nn
except ImportError:          # PyTorch es opcional: el resto del pipeline no lo usa
    torch = None


def hay_torch() -> bool:
    return torch is not None


def dispositivo(preferir_gpu: bool = True):
    """'cuda' si hay GPU disponible y se prefiere; si no, 'cpu'."""
    if torch is None:
        raise ImportError("PyTorch no está instalado (ver el docstring de src/red_gpu.py)")
    return torch.device("cuda" if preferir_gpu and torch.cuda.is_available() else "cpu")


def info_gpu() -> dict:
    """Qué ve PyTorch: versión, CUDA y la tarjeta."""
    if torch is None:
        return {"pytorch": "no instalado", "cuda_disponible": False}
    info = {"pytorch": torch.__version__, "cuda_de_pytorch": torch.version.cuda,
            "cuda_disponible": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({"tarjeta": p.name, "memoria_gb": round(p.total_memory / 1e9, 1),
                     "capacidad_computo": f"{p.major}.{p.minor}"})
    return info


class RedNeuronalTorch:
    """Perceptrón multicapa en PyTorch, con la interfaz de modelado.RedNeuronal."""

    def __init__(self, capas=(16,), alpha=1e-4, semillas: int = 5, epocas: int = 200,
                 lote: int = 256, lr: float = 1e-3, preferir_gpu: bool = True):
        self.capas, self.alpha, self.semillas = tuple(capas), alpha, semillas
        self.epocas, self.lote, self.lr = epocas, lote, lr
        self.dispositivo = dispositivo(preferir_gpu)
        self.escala = StandardScaler()
        self.redes: list = []

    def _red(self, entradas: int):
        bloques, previo = [], entradas
        for n in self.capas:
            bloques += [nn.Linear(previo, n), nn.ReLU()]
            previo = n
        bloques.append(nn.Linear(previo, 1))
        return nn.Sequential(*bloques).to(self.dispositivo)

    def fit(self, X, y):
        Z = torch.as_tensor(self.escala.fit_transform(X), dtype=torch.float32,
                            device=self.dispositivo)
        Y = torch.as_tensor(np.asarray(y), dtype=torch.float32,
                            device=self.dispositivo).reshape(-1, 1)
        perdida = nn.BCEWithLogitsLoss()
        self.redes = []
        for semilla in range(self.semillas):
            torch.manual_seed(semilla)
            red = self._red(Z.shape[1])
            opt = torch.optim.Adam(red.parameters(), lr=self.lr, weight_decay=self.alpha)
            gen = torch.Generator(device=self.dispositivo).manual_seed(semilla)
            red.train()
            for _ in range(self.epocas):
                orden = torch.randperm(len(Z), generator=gen, device=self.dispositivo)
                for i in range(0, len(Z), self.lote):
                    idx = orden[i:i + self.lote]
                    opt.zero_grad()
                    perdida(red(Z[idx]), Y[idx]).backward()
                    opt.step()
            red.eval()
            self.redes.append(red)
        return self

    def proba_escalada(self, Z) -> np.ndarray:
        Zt = torch.as_tensor(np.asarray(Z), dtype=torch.float32, device=self.dispositivo)
        with torch.no_grad():
            p = torch.stack([torch.sigmoid(red(Zt)).ravel() for red in self.redes]).mean(0)
        return p.cpu().numpy()

    def predict_proba(self, X) -> np.ndarray:
        p = self.proba_escalada(self.escala.transform(X))
        return np.column_stack([1 - p, p])
