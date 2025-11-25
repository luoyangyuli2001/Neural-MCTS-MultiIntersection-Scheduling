# Neural Monte Carlo Tree Search for Unsignalized Intersection Scheduling

This repository contains the implementation of **Parallel Neural Monte Carlo Tree Search (PNMCTS)** for scheduling platoons of connected automated vehicles at unsignalized intersections.

For technical details, please refer to our paper: [arXiv:2410.18786](https://arxiv.org/abs/2410.18786)

---

## Project Structure

```
.
|-- learn.py                 # Main entry point (training & inference)
|-- _MCTS.py                 # Monte Carlo Tree Search implementation
|-- ScheduleGame_.py         # Game environment (board representation)
|-- Coach_Multiprocess.py    # Multi-process self-play coordinator
|-- scenarios.py             # Intersection topology & conflict definitions
|
|-- NeuralNetworks/          # Neural network architectures
|   |-- NNet.py              # Network wrapper (training & inference)
|   +-- RTSNNet.py           # Network architectures
|
|-- src/                     # Configuration
|   |-- config.py            # Global parameters
|   +-- config_class.py      # Training configuration class
|
|-- platoon.py               # Vehicle platoon class
|-- intersection.py          # Intersection geometry utilities
|
|-- sim/                     # SUMO network files (user-provided)
|-- model/                   # Trained model checkpoints
+-- results/                 # Training results & board seeds
```

---

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- SUMO 1.18+

## Usage

### Training

```bash
python learn.py
```

### Inference

Modify `learn.py`:
```python
LOAD_MODE = 1  # Change from 0 to 1
```

Then run:
```bash
python learn.py
```

### Configuration

Key parameters in `src/config_class.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `numIters` | 100 | Training iterations |
| `numEps` | 50 | Episodes per iteration |
| `n_play_out` | 100 | MCTS simulations per move |
| `c_puct` | 3.25 | Exploration constant |
| `lr` | 1e-3 | Learning rate |

### Switching Scenarios

Configure SUMO network file in `scenarios.py`:
```python
# Single 4-way 3-lane intersection
net_file = 'sim/single_4_3.net.xml'

# 3x3 grid network
net_file = 'sim/intersection.net.xml'
```

---

## Results

- Single intersection: **95%** success rate on unseen scenarios
- Crossing time reduction: **43%** (light traffic), **52%** (heavy traffic) vs. FIFO
- 3x3 network: **74.5%** travel time reduction vs. PressLight

---

## Citation

```bibtex
@article{shi2024applying,
  title={Applying Neural Monte Carlo Tree Search to Unsignalized Multi-intersection Scheduling for Autonomous Vehicles},
  author={Shi, Yucheng and Wang, Wenlong and Tao, Xiaowen and Dusparic, Ivana and Cahill, Vinny},
  journal={arXiv preprint arXiv:2410.18786},
  year={2024}
}
```

---

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

This work was supported by Science Foundation Ireland under Grant number 18/CRT/6223 and 21/FFP-A/8957.
