# XQCNN-Crack: Explainable Hybrid Quantum-Classical Structural Crack Classification

**Author:** Adithya Kumar Sridhar  
**Research:** MSc Artificial Intelligence and Data Science, University of East London  
**Environment:** Google Colab / PyTorch / PennyLane

## Overview
Original dissertation notebook with saved experimental outputs, classical CNN comparisons, hybrid variational quantum classifier, explainability and ablation. This is a research archive, not a newly reproduced or deployment-ready system.

## Architecture
```mermaid
flowchart TD
 A[Two prepared dataset volumes] --> B[CLAHE and stratified split]
 B --> C[Baseline CNN]
 B --> D[EfficientNetV2-S]
 B --> E[ResNet-50]
 D --> F[Feature compression]
 F --> G[Variational quantum circuit]
 G --> H[Four-class prediction]
 H --> I[Grad-CAM, GradientSHAP, LIME and PSA]
 C --> J[Evaluation]
 D --> J
 E --> J
 H --> J
```

## Dataset
The original notebook identifies [CrackSeg9k](https://doi.org/10.7910/DVN/EGIEBY) as its source. The prepared two-volume dataset contains 27,477 files: Heads 9,159; Images 5,413; Masks 9,159; Images-2 3,746. These are folder-derived labels; their semantic interpretation and the relationship between masks and source images need independent validation. The original prepared volumes are not included. Downloading the cited source alone may not recreate the prepared dataset. Check redistribution permissions before publishing images.

## Repository structure
- `XQCNN_Crack_Colab.ipynb`: original code and saved outputs (student identifier removed from title).
- `results/recorded_metrics.csv`: transcribed saved metrics.
- `results/recorded_logs.txt`: selected original logs.
- `figures/`: PNG outputs extracted directly from notebook.
- `requirements.txt`: inferred dependencies, not a locked environment.
- `CITATION.cff`: citation metadata.

## Google Colab
1. Upload the notebook to Colab and select a GPU runtime (original logs show Tesla T4).
2. Prepare the original dataset folders in Google Drive: `MyDrive/Final-Dataset-Vol1/{Heads,Images,Masks}` and `MyDrive/Final-Dataset-Vol2/Images-2`.
3. Run imports, mount Drive, verify paths, and execute preprocessing and classical training cells in order.
4. Install quantum dependencies in the supplied cell. For a fresh hybrid run, review the circuit configuration, set `RESUME_P1_DONE=False` and set the intended full phase-two epoch count (the archived cell is configured for a resumed run). For checkpoint continuation, supply your own trusted original checkpoint and follow the resume cell. Never load untrusted checkpoints.
5. Run evaluation, XAI and ablation cells. Export results from Drive. Training may take hours; the original hybrid phase-two continuation took 204.2 minutes.

Local Jupyter requires adapting the Colab Drive mount and paths; install dependencies with `python -m pip install -r requirements.txt`. No local runtime verification has been performed.

## Recorded results
| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline CNN | 99.07% | 0.9858 |
| EfficientNetV2-S | 99.68% | 0.9951 |
| ResNet-50 | 99.76% | 0.9962 |
| XQCNN-Crack | 99.00% | 0.9847 |
| Classical ablation | 75.76% | 0.7581 |

These are saved notebook results, not independently rerun. The hybrid report evaluates 4,096 examples; 4,122 were allocated to test, but `drop_last=True` excludes 26. The best classical model exceeds hybrid accuracy by 0.76 percentage points. The ablation gap is 23.24 percentage points, not proof of quantum advantage.

## Explainability
Grad-CAM, Captum GradientSHAP, LIME and input-feature parameter shift attribution (PSA) are implemented. The saved PSA output has a 4 x 8 sensitivity matrix. The attribution method needs independent mathematical and empirical validation.

## Limitations and reproducibility roadmap
- The initial circuit configuration specifies 8 qubits, 16 features and 3 layers. Saved resume logs specify 4 qubits, 8 features and 3 layers. The recorded hybrid result should not be attributed to an independently verified 8-qubit run. Checkpoint files are absent.
- The classical ablation uses cached features and lacks the hybrid end-to-end fine-tuning phase. Parameter counts and training schedules are not matched; repeat with controlled budgets and multiple seeds.
- The saved 27/27 internal audit does not establish absence of image duplicates, mask/source leakage or scene-level overlap. Use source-grouped splits and duplicate checks.
- Folder labels and prepared dataset provenance need verification. This is image classification, not validated pixel-level crack segmentation.
- No agentic AI implementation is present in the supplied dissertation notebook; it is not claimed here.
- Original code is archived without algorithmic changes. Full execution, exact dependency versions, raw predictions and checkpoints remain unverified or unavailable.
- Review university and intended publication policies before public release. No full manuscript is bundled.

## Technology stack
Python, PyTorch, torchvision, PennyLane, OpenCV, scikit-learn, Captum, LIME, scikit-image, NumPy, pandas, matplotlib and seaborn.
