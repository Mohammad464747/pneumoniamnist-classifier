# PneumoniaMNIST

Logistic regression and a small CNN classify 28 × 28 pediatric chest X-rays as Normal or Pneumonia.

## Run

Open [the browser demo](docs/demo/index.html), choose an X-ray and select **Analyze**. Images stay on your device. The demo is for education.

To train on a CPU, use Python 3.10:

```bash
python -m pip install -r requirements.txt
python train.py --offline
```

On Windows or Linux, you can install the CPU wheel first: `python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`.

## Results

| Model | Balanced accuracy | Sensitivity | Specificity |
| --- | ---: | ---: | ---: |
| Logistic regression | 79.87% | 98.21% | 61.54% |
| Small CNN | 81.84% | 97.44% | 66.24% |

Both models used the same 624 official test images and a cutoff of 0.50. [Report](docs/report.pdf) · [External results](docs/external-hwcmc.md)

[Dataset: PneumoniaMNIST (CC BY 4.0)](https://zenodo.org/records/10519652)
