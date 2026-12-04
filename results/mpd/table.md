| Method | T | S (%) | collision-free samples (%) | I (%) | PL | smoothness | Var |
|---|---|---|---|---|---|---|---|
| **Panda Spheres** | | | | | | | |
| RRT-Connect + smoothing (20/ctx) | 1.62s | 99.0±9.9 | 98.5±10.0 | 0.1±0.5 | 5.8±1.6 | 0.0±0.0 | 10.2±10.9 |
| GPMP-style trajopt (no learned prior) | 5.00s | 100.0±0.0 | 65.5±21.7 | 3.8±6.3 | 9.3±1.0 | 0.1±0.0 | 87.5±7.3 |
| Diffusion prior, no guidance | 0.70s | 71.0±45.4 | 26.6±36.6 | 18.7±13.3 | 6.5±1.9 | 0.3±0.1 | 6.6±8.8 |
| **MPD (diffusion + guidance)** | 2.33s | 98.0±14.0 | 67.9±32.1 | 0.9±1.3 | 7.6±2.2 | 0.2±0.2 | 20.7±15.9 |
| **Panda Spheres + Extra Obstacles** | | | | | | | |
| RRT-Connect + smoothing (20/ctx) | 1.92s | 100.0±0.0 | 97.7±4.8 | 1.0±2.3 | 6.7±2.4 | 0.0±0.1 | 24.0±21.8 |
| GPMP-style trajopt (no learned prior) | 5.58s | 97.0±17.1 | 34.3±21.6 | 4.3±6.9 | 9.5±1.1 | 0.2±0.1 | 82.2±10.6 |
| Diffusion prior, no guidance | 0.62s | 36.0±48.0 | 17.6±33.9 | 29.3±16.4 | 5.5±1.5 | 0.2±0.1 | 2.6±3.2 |
| **MPD (diffusion + guidance)** | 2.55s | 93.0±25.5 | 55.2±39.1 | 1.7±2.5 | 7.1±2.3 | 0.3±0.3 | 13.7±10.9 |
