# ActiveMedAgent: Learning What to Ask — Information Acquisition for Medical VLMs

**TL;DR:** Medical VLMs improve dramatically with active information acquisition, but make poor decisions about *what* to request — especially smaller models. A lightweight learned policy (485-parameter MLP, trained on CPU in seconds) nearly doubles GPT-4o-mini's diagnostic accuracy by learning the optimal acquisition strategy from diagnostic trajectories.

## Key Findings

- **Active acquisition matters:** Requesting clinical context improves diagnostic accuracy by +16–25% over image-only baselines across two medical domains
- **VLMs are bad at deciding what to request:** On GPT-4o-mini, unguided acquisition is *worse* than no acquisition at all (the "information overload" effect)
- **Learned policies fix this:** A 485-parameter MLP trained from trajectory rewards recovers 69% of the performance gap (p < 0.0001)
- **Weaker models benefit 6.1x more:** PolicyNet lifts GPT-4o by +4% but GPT-4o-mini by +24.5% — as the field pushes toward cheaper models for deployment, learned acquisition becomes essential

## Architecture

The agent uses a **tool-use architecture** with structured function calls (`request_information`, `commit_diagnosis`), enabling:
- Formally verifiable acquisition traces
- Information-theoretic analysis (entropy, information gain) from structured probability reports
- Principled stopping criteria based on belief dynamics, not raw confidence

### Training Pipeline

```
Phase 1: Trajectory Collection
  Run zero-shot agent → record (state, action, reward) per step
  Reward = MRR improvement after each acquisition

Phase 2: Policy Learning (three approaches)
  ├── RewardWeightedICL — successful trajectories as few-shot examples
  ├── PolicyNetwork — 485-param MLP: [channels, confidence, step] → channel selection
  └── SelfReflectivePolicy — VLM critiques own failures → generates acquisition rules

Phase 3: Evaluation
  Compare: passive | zero-shot | learned policies
```

### What the Policy Learns

The MLP discovers a clinically sensible acquisition order without any clinical supervision:

| Step | Top Channel (probability) | Interpretation |
|------|---------------------------|----------------|
| 1 | Chief complaint (90%) | Always get symptoms first |
| 2 | Demographics (52%) or Investigations (29%) | Context-dependent |
| 3 | Medical history (42%) or Investigations (38%) | Fill remaining gaps |

Top features driving decisions: **step index** > **confidence level** > **confidence gap** — the model learns that *when* to request matters as much as *what* to request.

## Datasets

| Dataset | Domain | Task | Channels |
|---------|--------|------|----------|
| **NEJM Image Challenge** | Multi-specialty | 5-way diagnosis from medical images | Image, Demographics, Chief Complaint, Medical History, Exam Findings, Investigations |
| **OLIVES** | Ophthalmology | Biomarker profile ranking from OCT | OCT scan, Additional OCT slices, Clinical measurements, Biomarker hints, Disease context |

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Set API keys
cp .env.example .env
# Edit .env with your OpenAI/Anthropic keys

# Demo with synthetic cases (no data needed)
python demo.py --backend openai --budget 2

# Full training pipeline on NEJM
python run_full_experiment.py --n_train 70 --n_test 30 --budget 3

# Large-scale evaluation with GPT-4o-mini
python run_large_scale.py --n_test 200 --budget 3 --backend openai_mini

# Generate paper figures
python paper_figures.py

# Statistical analysis
python statistical_tests.py
```

## Project Structure

```
activeagent/
├── agent.py               # Core tool-use acquisition agent
├── api_client.py           # Multi-backend VLM client (OpenAI, Anthropic, Together)
├── tools.py                # Tool definitions (request_information, commit_diagnosis)
├── information_gain.py     # Entropy, IG, stopping criteria
├── config.py               # Configuration and channel definitions
├── prompts.py              # 3 prompt variants for robustness analysis
│
├── trajectory.py           # Phase 1: trajectory collection with per-step rewards
├── policy.py               # Phase 2: three learned acquisition policies
├── train.py                # Full training pipeline orchestration
│
├── datasets/
│   ├── base.py             # Abstract dataset + channel interface
│   ├── nejm.py             # NEJM Image Challenge loader
│   └── olives.py           # OLIVES ophthalmology loader
│
├── evaluation/
│   ├── __init__.py          # MRR, Acquisition Efficiency, calibration
│   └── analysis.py          # Cross-dataset analysis + figure generation
│
├── statistical_tests.py    # McNemar's test, paired bootstrap, Wilson CIs
├── paper_figures.py        # Paper-ready figure generation
├── comprehensive_analysis.py  # PolicyNet weight analysis, cost efficiency
├── demo.py                 # Dry-run on synthetic cases
│
├── run_full_experiment.py  # NEJM training pipeline
├── run_olives_experiment.py # OLIVES training pipeline
├── run_large_scale.py      # Large-scale evaluation (200+ cases)
└── run_extended_analysis.py # Prompt robustness + extended test set
```

## Citation

```bibtex
@article{activemedagent2026,
  title={ActiveMedAgent: Learning What to Ask -- Information Acquisition Policies for Medical Vision-Language Models},
  author={},
  year={2026}
}
```
