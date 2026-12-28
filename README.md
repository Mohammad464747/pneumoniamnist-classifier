# PneumoniaMNIST

How do two models read the same chest X-ray? This project compares logistic regression and a small convolutional neural network (CNN) on pediatric chest X-rays. Both models make one of two predictions: **Normal** or **Pneumonia**.

## Try the demo

Open the [live demo](https://mohammad464747.github.io/pneumoniamnist-classifier/demo/), choose a JPG, PNG, or WebP image, and click **Analyze**. You'll see both predictions side by side. Open **Prediction details** to see the model scores and the cutoff used to make each decision.

The image is processed in your browser and stays on your device. The demo is for learning about image classification and should not be used for diagnosis.

## How it works

The models use grayscale images resized to **28 × 28 pixels**. Logistic regression treats each image as a list of pixel values. The CNN looks at small groups of neighboring pixels and learns patterns from them. The same test images and the same decision cutoff are used to compare the two models.

## Results

The table shows results on the 624 images in the official PneumoniaMNIST test split, using a cutoff of 0.50. Sensitivity is how often the model correctly spotted pneumonia. Specificity is how often it correctly recognized a normal image. Balanced accuracy is the average of those two numbers.

| Model | Balanced accuracy | Sensitivity | Specificity |
| --- | ---: | ---: | ---: |
| Logistic regression | 79.87% | 98.21% | 61.54% |
| Small CNN | 81.84% | 97.44% | 66.24% |

On this test set, the CNN correctly recognized more normal images, while logistic regression caught slightly more pneumonia cases. Both models performed differently on independent X-ray collections. On HWCMC, for example, they missed a much larger share of pneumonia cases than on PneumoniaMNIST.

## Train locally

Use Python 3.10. Training runs on a CPU with the dataset included in the repository.

```bash
python -m pip install -r requirements.txt
python train.py --offline
```

On Windows or Linux, you can install the CPU build of PyTorch first with `python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`.

[Project report](docs/report.pdf) · [External test results](docs/external-hwcmc.md) · [PneumoniaMNIST dataset (CC BY 4.0)](https://zenodo.org/records/10519652)
