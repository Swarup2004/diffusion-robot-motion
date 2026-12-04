| Method | T | S (%) | collision-free samples (%) | I (%) | PL | smoothness | Var |
|---|---|---|---|---|---|---|---|
| **Panda Spheres** | | | | | | | |
| RRT-Connect + smoothing (20/ctx) | 1.62s | 99.0±9.9 | 98.5±10.0 | 0.1±0.5 | 5.8±1.6 | 0.0±0.0 | 10.2±10.9 |
| GPMP-style trajopt (no learned prior) | 5.00s | 100.0±0.0 | 65.5±21.7 | 3.8±6.3 | 9.3±1.0 | 0.1±0.0 | 87.5±7.3 |
| Diffusion prior, no guidance | 0.77s | 77.0±42.1 | 26.7±35.4 | 18.8±12.4 | 6.5±1.7 | 0.3±0.1 | 7.2±8.0 |
| **MPD (paper setting: inpainting only)** | 2.50s | 99.0±9.9 | 70.6±29.4 | 0.7±0.9 | 7.9±2.5 | 0.2±0.2 | 26.6±18.3 |
| MPD + FiLM start/goal conditioning (ours) | 2.33s | 98.0±14.0 | 67.9±32.1 | 0.9±1.3 | 7.6±2.2 | 0.2±0.2 | 20.7±15.9 |
| MPD, only 500 contexts of data (paper's amount) | 2.48s | 94.0±23.7 | 60.4±37.7 | 1.3±2.7 | 7.2±2.2 | 0.2±0.2 | 16.0±16.9 |
| **Panda Spheres + Extra Obstacles (never seen in training)** | | | | | | | |
| RRT-Connect + smoothing (20/ctx) | 1.92s | 100.0±0.0 | 97.7±4.8 | 1.0±2.3 | 6.7±2.4 | 0.0±0.1 | 24.0±21.8 |
| GPMP-style trajopt (no learned prior) | 5.58s | 97.0±17.1 | 34.3±21.6 | 4.3±6.9 | 9.5±1.1 | 0.2±0.1 | 82.2±10.6 |
| Diffusion prior, no guidance | 0.72s | 40.0±49.0 | 17.7±32.0 | 28.7±15.9 | 5.3±1.2 | 0.3±0.1 | 3.8±3.2 |
| **MPD (paper setting: inpainting only)** | 2.69s | 97.0±17.1 | 53.0±37.4 | 1.6±2.2 | 7.6±2.6 | 0.3±0.4 | 19.8±19.0 |
| MPD + FiLM start/goal conditioning (ours) | 2.55s | 93.0±25.5 | 55.2±39.1 | 1.7±2.5 | 7.1±2.3 | 0.3±0.3 | 13.7±10.9 |
