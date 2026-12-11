## Notebook overview

`ppo_grid_hiperparametros.ipynb` is a training pipeline for drone control policies in Isaac Lab. It trains PPO policies (`rsl-rl`) with a **built-in random hyperparameter search**: the notebook samples a configurable number of configurations (35 by default) from a defined search space, with a fixed seed so the search is reproducible. It then generates one config file per sample, launches all the training runs, and keeps the best checkpoint of each. This search is the core of the notebook. It lets you compare many PPO configurations under identical conditions with a single execution.

To support this, some base Isaac Lab files were modified (the training runner, the play script and the evaluation utilities) so that the most relevant metrics are saved during training and evaluation. These include reward terms, termination causes, per-episode results and 3D trajectories. The notebook reads them to rank the configurations and to compare train and test performance.

The pipeline covers the full workflow:

1. **Setup:** execution mode (Windows or Linux), result folders and run parameters.
2. **Random search:** generation of the PPO configurations and of the script that trains them.
3. **Training:** execution of all runs in Isaac Lab, with the best model of each one saved.
4. **Analysis:** ranking of the configurations by reward, termination causes and stability.
5. **Test and trajectories:** evaluation of the best models and plots of tracking against the reference.
6. **Robustness evaluation:** tests across seeds, actuator delays and wind conditions, including out-of-range ones.
7. **Metrics and radar:** five normalized scores (stability, tracking, smoothness, safety, robustness), a Global Score and radar charts.

The environment randomizes the reference routes in every episode, as well as the drone mass, actuator delay and wind. This makes the trained policies robust to varied flights, not to a single trajectory.

The notebook is also a reusable pipeline: to train other drone models, only the environment files need to change (dynamics, rewards, route generation), while the search, training and evaluation stay the same. The `env_23` notebook adds a final cell that compares the two best models obtained from different route configurations.

## Configuration

All paths and run settings are defined in the first cells of `ppo_grid_hiperparametros.ipynb`. Every later cell reads them, so they are set once at the top.

### Cell 0: general parameters

| Variable | What it controls |
|---|---|
| `execution_mode` | `"W"` generates PowerShell scripts for Windows. `"L"` generates bash scripts for Linux/Docker. |
| `experiment_name` / `task_name` | Name of the experiment (e.g. `command18`) and the matching task (`Command18`). Together with the config index they form the run name `ppo_random_<experiment_name>_<n>` and the task id `Isaac-<task_name>-Aerotaxi-RANDOM-<n>`. |
| `cfg_dir` | Folder where the PPO config files and the run scripts (`run_all.ps1` / `run_all.sh`, `run_tests_*.ps1` / `.sh`) are written. |
| `path_resultados` | Training results folder: `reward_best_models.csv`, `rewards_play_PPO.csv`, the `best_model_*.pt` checkpoints, `exported/` policies and `trayectorias_3d/` trajectories. |
| `path_resultados_ev2` | Robustness evaluation folder: `rewards_play_PPO.csv`, `metricas_robustez_<run>.csv` and the radar and metric figures. |
| `isaaclab_bat` | Path to `isaaclab.bat` (Windows) or `isaaclab.sh` (Linux). |
| `train_script` / `play_script` | Paths to `train.py` and `play.py`. |
| `num_iter` | Training iterations per run (default 4001). |
| `num_steps_per_env` | Rollout length per environment and update (default 128). |
| `test_seed` | Seed used for the test runs and for the delay and wind evaluations (default 1001). |

`id_task` and `powershell_script` are derived from the values above.

Both the Windows and the Linux branches define their own set of paths. Only the branch matching `execution_mode` is used.

### Cell 1: hyperparameter grid

- `param_options` is the search space: `init_noise_std`, actor and critic sizes, activation, loss and clip coefficients, entropy, epochs and mini-batches, learning rate, `gamma`, `lam`, `max_grad_norm` and `desired_kl`.
- `num_trials` is the number of configurations (default 35). `random.seed(19)` makes the sampling reproducible, so the same configuration index has the same hyperparameters in every notebook.
- The training script launches each run with `--num_envs 8196 --headless` (variable `num_envs_i`).
- The cell writes one `ppo_random_<experiment_name>_<n>_cfg.py` per configuration into `cfg_dir`, plus the script that runs all of them.

### Cell 2: training execution

Runs the script generated in cell 1 (`powershell.exe` on Windows, `bash` on Linux) and streams its output. It has no settings of its own.

### Evaluation cells

- **Trajectory recording** (`RECORD_STATES`, `DIR_TRAYECTORIAS`): runs the target model with 256 environments and saves `tracking_3D_<run>.csv` into `trayectorias_3d/`. `MODELO_OBJETIVO` is taken automatically from the best model of the train-vs-test ranking.
- **Robustness evaluation** (`num_envs_eval`, `eval_seeds`, `eval_delays`, `eval_winds`): defines the 15 evaluations (5 seeds, 5 actuator delays, 5 wind conditions) and writes the scripts that run them. Results go to `path_resultados_ev2`.

### Last cell of the env_23 notebook: comparison of the two best models

The last cell of the `env_23` notebook compares the best model of `env_22` with the best model of `env_23`: robustness metrics, failures, Global Score and position error.

**This cell does not use the paths from cell 0.** It defines its own result locations, and they must point to the folders where each environment saved its data:

| Variable | Points to |
|---|---|
| `base` | Parent folder that contains the results of both environments (one value for Windows and another for Linux, chosen by `execution_mode`). |
| `rutas_grid["env_22"]` / `rutas_grid["env_23"]` | Training results folder of each environment (`resultados_grid_command_v22` and `resultados_grid_command_v23`). It must contain `trayectorias_3d/tracking_3D_<run>.csv`. |
| `rutas_ev2["env_22"]` / `rutas_ev2["env_23"]` | Robustness evaluation folder of each environment (`resultados_env22_ev2` and `resultados_env23_ev2`). It must contain `metricas_robustez_<run>.csv`. |
| `run_id` | Name of the compared model (`ppo_random_command18_4`). It must be the same in both environments. |
| `UMBRAL_ERROR` | Position error threshold, computed from `MAX_POS`. |

The comparison figure is saved as `comparativa_env22_vs_env23.png` inside `base`.

Because both environments use the same `experiment_name`, their runs have identical names. Keep the results of each environment in separate folders (`v22` and `v23`), otherwise their files overwrite each other.