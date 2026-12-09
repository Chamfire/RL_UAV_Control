# Aerotaxi RL: seguimiento de un punto de referencia móvil con PPO (Isaac Lab)

Entrenamiento y evaluación de una política de control para un aerotaxi eléctrico de despegue vertical (≈2000 kg, 4 rotores) que debe seguir un punto de referencia móvil en 3D. La política se entrena con PPO (`rsl-rl`) sobre Isaac Lab y se evalúa en robustez frente a semillas, retardos de actuador y viento.

Proyecto desarrollado para un TFM y un artículo para IEEE RA-L.

## Contenido

- [Descripción](#descripción)
- [Requisitos](#requisitos)
- [Entorno de simulación](#entorno-de-simulación)
- [Entrenamiento](#entrenamiento)
- [Evaluación](#evaluación)
- [Métricas y radar](#métricas-y-radar)

## Descripción

La política recibe 16 observaciones a 50 Hz y produce 4 acciones (una por rotor). El dron debe seguir un punto de referencia generado aleatoriamente en cada episodio (25 s, 1250 pasos), manteniendo estabilidad de actitud y sin caerse.

Puntos principales:

- Referencia aleatoria generada por `ReferenceGenerator` (`dynamics_utils.py`): velocidad y aceleración limitadas, valla y límites de altura, giro de rumbo y cambios de velocidad vertical.
- Modelo de rotores con empuje por rotor acotado, arrastre aerodinámico y asimetría delantero/trasero.
- Aleatorización de dinámica: masa, retardo de actuador (`ActuatorLag`) y viento con ráfagas (`OUWind`).
- Entrenamiento masivo en paralelo (8196 entornos) y búsqueda aleatoria de hiperparámetros.
- Evaluación de robustez automatizada, con tablas, radar de 5 ejes y gráficas comparativas.

## Requisitos

- NVIDIA Isaac Sim 5.1 e Isaac Lab (probado con `isaaclab` 0.54.x).
- `rsl-rl`, PyTorch, `pandas`, `numpy`, `matplotlib`.
- GPU NVIDIA con VRAM suficiente para 8196 entornos en paralelo.
- Windows (`isaaclab.bat`) o Linux/Docker (`isaaclab.sh`).

## Entorno de simulación

| Elemento | Descripción |
|---|---|
| Observaciones | 16, a 50 Hz (`step_dt = 0.02 s`) |
| Acciones | 4 (empuje por rotor) |
| Episodio | 25 s (1250 pasos) |
| Referencia | Aleatoria, con velocidad y aceleración acotadas, valla y límites de altura |
| Aleatorización | Masa (hasta 2200 kg), retardo de actuador, viento con ráfagas |
| Actuador | Empuje por rotor acotado; ω entre 0.5 y 1.5 ω_hover |
| Política | Actor MLP 16→64→64→4; normalización de observaciones exportada con el modelo |

**Recompensas** (pesos definidos en `RewardsCfg`):

- `rew_pos2`: seguimiento de posición (gaussiana del error).
- `rew_track_vel3`: alineación de la velocidad con la velocidad de referencia.
- `rew_heading`: alineación del morro con la dirección de avance.
- `rew_attitude_stability2` y `rew_ang_vel_stability4`: estabilidad de actitud y de velocidad angular.
- `rew_action_rate`: penalización del cambio de acción.

**Terminaciones**: `bad_attitude` (|roll| o |pitch| > 60°), `below_min_altitude`, `safety_shutdown` y `time_out`.

## Entrenamiento

Los entrenamientos se lanzan desde el notebook `ppo_grid_hiperparametros.ipynb`, que genera:

- una configuración PPO por experimento (búsqueda aleatoria con semilla fija, 35 configuraciones),
- el script de ejecución (`run_all.ps1` en Windows o `run_all.sh` en Linux).

La ejecución se selecciona al principio del notebook:

```python
execution_mode = "W"        # "W" = Windows (PowerShell), "L" = Linux (bash)
experiment_name = "command18"
task_name = "Command18"
```

Parámetros comunes: 4001 iteraciones, 128 pasos por entorno y actualización, 8196 entornos, `schedule = "adaptive"` y normalización empírica de observaciones. El mejor checkpoint de cada configuración se guarda como `best_model_<run>_<num_envs>.pt`.

## Evaluación

Evaluación de un modelo con grabación de trayectorias:

```bash
isaaclab.sh -p play.py \
  --task Isaac-Command18-Aerotaxi-RANDOM-4 \
  --num_envs 256 --headless --seed 1001 \
  --checkpoint best_model_ppo_random_command18_4_8196.pt \
  --record_states --states_csv_dir trayectorias_3d
```

Evaluaciones de robustez (1024 entornos, 15 evaluaciones por modelo):

| Grupo | Condiciones |
|---|---|
| Multisemilla | semillas 1001-1005 |
| Retardo | 0, 20, 40 ms y fuera de rango: 80, 120 ms |
| Viento | 0 m/s; 4 m/s (g = 1.5); 8 m/s (g = 2); fuera de rango: 12 m/s (g = 3.5) y 16 m/s (g = 5) |

El retardo y el viento se controlan con las variables de entorno `AEROTAXI_TAU_MS`, `AEROTAXI_WIND_MS` y `AEROTAXI_GUST_STD`.

Salidas por modelo: `metricas_robustez_<run>.csv`, `radares_<run>_<n>envs.png`, `metricas_<run>_<n>envs.png` y `tracking_3D_<run>.csv` con las trayectorias.

## Métricas y radar

Cinco ejes normalizados a 0-100 %: **Estabilidad**, **Tracking**, **Suavidad**, **Seguridad** (éxito) y **Robustez**. El **Global Score** pondera Tracking 0.35, Seguridad 0.25, Estabilidad 0.20, Robustez 0.10 y Suavidad 0.10.

Para el seguimiento de posición, el tope `MAX_POS = 1.5` equivale a un error de ≈2.4 m, calculado con `rew_pos2 = 2·exp(-0.05·e²)`. Por encima de ese error el término de posición deja de contar como 100 % de tracking.

El notebook incluye además una figura comparativa entre dos modelos entrenados con rutas distintas: caídas (%), Global Score y error de posición por condición de evaluación.