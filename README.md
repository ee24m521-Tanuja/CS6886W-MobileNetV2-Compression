MobileNet-v2 Compression on CIFAR-10
Implementation for CS6886W Assignment 2. This project trains a CIFAR-10-adapted MobileNet-v2 and evaluates manually implemented post-training quantization of weights and activations at multiple bit widths.
Repository: https://github.com/ee24m521-Tanuja/CS6886W-MobileNetV2-Compression

Results
The FP32 baseline achieved 92.56% best CIFAR-10 test accuracy.
The selected balanced configuration is W6-A6:
Metric	                        Result
Test accuracy	                92.11%
Accuracy drop from FP32	        0.45 percentage points
Weight compression ratio	    4.56x
Activation compression ratio	5.33x
Total compression ratio	        4.98x
Total compressed memory metric	4.148 MB
Memory reduction	            79.91%

Project Structure
```text
.
+-- compression/
¦   +-- memory.py
¦   +-- quantization.py
+-- models/
¦   +-- mobilenetv2.py
+-- utils/
¦   +-- data.py
+-- train.py
+-- evaluate_compression.py
+-- sweep.py
+-- requirements.txt
+-- README.md
```
Run on Kaggle
Create a Kaggle Notebook.
Enable a GPU from Settings -> Accelerator -> GPU.
Clone the repository and install dependencies:
```bash
%cd /kaggle/working
!git clone https://github.com/ee24m521-Tanuja/CS6886W-MobileNetV2-Compression.git
%cd CS6886W-MobileNetV2-Compression
!pip install -q -r requirements.txt
```
If Weights & Biases authentication is required:
```python
import wandb
wandb.login()
```
CIFAR-10 is downloaded automatically by the scripts.
Train the FP32 Baseline
```bash
!python train.py \
    --epochs 150 \
    --batch-size 128 \
    --lr 0.05 \
    --weight-decay 0.00004 \
    --label-smoothing 0.1 \
    --width 1.0 \
    --dropout 0.2 \
    --seed 42 \
    --output outputs \
    --wandb
```
Outputs:
```text
outputs/best.pt
outputs/history.json
```
Evaluate the Selected W6-A6 Configuration
```bash
!python evaluate_compression.py \
    --checkpoint outputs/best.pt \
    --weight-bits 6 \
    --activation-bits 6 \
    --wandb
```
The script reports accuracy, weight/activation memory, compression ratios, total compressed memory, and total compression ratio.
Run the 10-Configuration Sweep
```bash
!python sweep.py \
    --checkpoint outputs/best.pt \
    --wandb
```
```bash
Weight Bits	Activation Bits
8	        8
6	        8
6	        6
4	        8
4	        6
4	        4
3	        6
3	        4
2	        4
2	        2
```
Compression Method

Weights: per-output-channel signed symmetric quantization.
Activations: per-tensor unsigned affine min-max quantization.
Simulation: scale calculation, rounding, clipping, and dequantization in the forward pass.
Quantized layers: all `Conv2d` and `Linear` weights; activations entering these layers.
FP32 values: BatchNorm parameters/statistics and biases.


Memory Measurement

Reported compressed memory is the analytical size of the intended packed low-bit representation, not checkpoint disk size.
Weight memory includes quantized weights, one FP32 scale per output channel, FP32 BatchNorm values, and FP32 biases. Activation memory is the sum of outputs from `Conv2d`, `Linear`, and `ReLU6` modules for one input sample, multiplied by the selected activation bit width.
Fake quantization reconstructs floating-point tensors for ordinary PyTorch computation. Therefore, the reported compressed size is an analytical packed-memory estimate rather than the physical storage occupied by fake-quantized tensors during execution.


Reproducibility

Dataset: CIFAR-10
Architecture: MobileNet-v2 adapted for 32x32 images
Epochs: 150
Batch size: 128
Optimizer: SGD with Nesterov momentum 0.9
Initial learning rate: 0.05
Scheduler: cosine annealing
Weight decay: 4e-5
Label smoothing: 0.1
Width multiplier: 1.0
Dropout: 0.2
Random seed: 42
