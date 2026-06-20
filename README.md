# Proximal Policy Optimization for Language Model Alignment
**Research Portfolio – Rifky Setiawan, Universitas Gadjah Mada (UGM)**

## Abstract

This repository provides an implementation of Reinforcement Learning from Human Feedback (RLHF) utilizing Proximal Policy Optimization (PPO). The primary objective is to align a causal language model's generated text with human-defined preferences, employing an independent reward model. The architecture features dual components: an active policy generating sequential outputs and an empirical reward model acting as a value function to guide gradient updates.

## Architecture Highlights

1. **Proximal Policy Optimization (PPO)**: Implements the clipped surrogate objective, bounding policy updates to prevent catastrophic degradation of the language generation space.
2. **Value Function Approximation**: Integrates a distinct baseline model to estimate advantage, significantly reducing the variance of policy gradient estimates.
3. **Kullback-Leibler (KL) Penalty**: Applies a dynamically adaptive penalty between the active policy and a frozen reference model to enforce strict regularization.

## Repository Structure

The framework is constructed with distinct abstraction boundaries:
- `gpt_sentiment.py`: Orchestrates the empirical risk minimization process, managing dataset construction, sequential trajectory sampling, and PPO cyclic execution.
- `hugging-face-code-commented/trl/trainer/ppo_trainer.py`: Contains the rigorous mathematical formulations for the PPO surrogate loss, advantage estimation via GAE, and gradient propagation.
- `hugging-face-code-commented/trl/core.py`: Encapsulates mathematical primitives, including Shannon entropy calculations, whitening operations, and token-level log-probability extractions.

## Execution Workflow

The framework operates via a cyclic mechanism:
- **Trajectory Sampling**: The active policy model receives discrete prompts and autoregressively generates text sequences.
- **Reward Estimation**: A dedicated sentiment-analysis pipeline evaluates generated sequences, allocating scalar rewards based on qualitative alignments.
- **Advantage Computation**: Rewards and value estimates construct generalized advantage estimates across token-wise generation steps.
- **Optimization Phase**: PPO parameters are updated through backpropagation of the surrogate loss mechanism across sampled epochs.

## Responsible Use and Research Intent

This implementation serves primarily as an academic artifact to demonstrate architectural comprehension and software engineering proficiency in reinforcement learning paradigms. It illustrates foundational methodologies for aligning large language models with intended behavioral profiles. It is strictly intended for research, study, and portfolio demonstration.

---
*Author: Rifky Setiawan | Universitas Gadjah Mada (UGM)*
