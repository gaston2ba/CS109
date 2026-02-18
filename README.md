# CS109 Project — Bayesian Task Time Estimator

A Streamlit app that uses a Bayesian (lognormal) model to estimate task durations, predict completion times, recommend activities by available time, and compare task categories via KL divergence.

## Contents

| Item | Location |
|------|----------|
| **Code** | [`CS_109_PROJECT.py`](CS_109_PROJECT.py) |
| **Demo video** | [OneDrive link](https://1drv.ms/v/c/dd62d0b22e098b20/EXN0rSpP-XNOszlmgiRM3-MBNACux6hQI0uDHssqHD7kpQ?e=Hv1aGV) — see also [demo/video_link.md](demo/video_link.md) |
| **PDF writeup** | [paper/CS_109_PROJECT_writeup.pdf](paper/CS_109_PROJECT_writeup.pdf) |

## Setup

```bash
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run "CS_109_PROJECT.py"
```

Or from the project root:

```bash
streamlit run CS_109_PROJECT.py
```

## Features

- Add task categories and log durations (minutes).
- Posterior prediction: expected time and 95% credible interval for the next task.
- Activity recommendation: suggest a task given how many minutes you have.
- KL divergence between two categories and a heatmap across all categories (lognormal models).

Data is stored in `task_data.json` in the project directory.
