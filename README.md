# Deep Q-Learning for Flappy Bird

A project by Cotea Carla that trains a Deep Q-Network (DQN) to play Flappy Bird from rendered game frames. The agent learns when to flap or stay idle using a stack of five grayscale frames.

[Project report (PDF)](main.pdf) · [LaTeX source](main.tex) · [Training and evaluation notebook](FlappyFiiRn.ipynb)

## Run the notebook

With Python and Git installed, run these commands from the project directory.

```sh
python -m pip install notebook torch gymnasium tqdm opencv-python numpy matplotlib
python -m pip install "git+https://github.com/YorKnEz/flappy-fii.git"
python -m notebook FlappyFiiRn.ipynb
```

Start at the imports cell because the commands above install the dependencies. Run the cells through evaluation in order. The notebook uses CUDA when available and falls back to the CPU. Training saves the agent to `states/model.pt` before evaluation.

The bundled checkpoint, [flappy_dqn.pkl](flappy_dqn.pkl), has four input channels and is incompatible with the notebook’s five-frame model. Running the notebook trains a checkpoint for the five-frame configuration.

## Environment and model

The project uses the `FlappyBird-fii-v0` Gymnasium environment with LiDAR disabled and the animated background removed. Each frame is cropped to remove the ground, resized to 84 × 84 pixels, converted to grayscale, and scaled to `[0, 1]`. The agent stacks the five most recent frames to capture motion.

| Event | Reward |
| --- | ---: |
| Pass a pipe | +1.0 |
| Stay alive | +0.1 |
| Move outside the screen | −0.5 |
| Die | −1.0 |

The network uses three convolutional layers with 32, 64, and 64 output channels. Their kernel sizes are 8, 4, and 3, with strides of 4, 2, and 1. ReLU follows the first two convolutional layers. The final feature map is flattened and passed through a 512-unit hidden layer with ReLU, followed by two Q-values, one per action.

## Training

The agent collects experience over 1,000 episodes of random actions, then trains for another 1,000 episodes using experience replay and ε-greedy action selection. It uses Adam, Smooth L1 loss, and gradient clipping. During training, the target network receives a soft update after each environment step and a hard update after every 10 completed episodes.

| Setting | Notebook value |
| --- | ---: |
| Replay buffer capacity | 50,000 transitions |
| Minimum replay size before learning | 1,000 transitions |
| Batch size | 32 |
| Discount factor (γ) | 0.99 |
| Learning rate | 0.00025 |
| Gradient norm limit | 10 |
| Soft target update coefficient (τ) | 0.005 |
| Initial ε / minimum ε | 0.1 / 0.001 |
| Linear ε decay | 50,000 training frames |

## Evaluation

![The bird just before touching a pipe in evaluation episode 4, with a score of 320](eval-episode-4-final.png)

[Watch evaluation episode 4 (MP4)](eval-episode-4.mp4)

The notebook evaluates the trained agent over 30 episodes with ε set to zero. The report records a prior evaluation averaging about 300 pipes and reaching about 700 in the best runs. An earlier notebook run averaged **223.3** across three episodes, with a maximum of **319**.


## Compile the report

With a LaTeX distribution installed, run PDFLaTeX twice to resolve cross-references.

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```
