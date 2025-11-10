# 🚀 Running on Google Colab

## Quick Start

### Option 1: Upload Notebook to Colab

1. **Upload the Notebook**
   - Go to [Google Colab](https://colab.research.google.com/)
   - Click "File" → "Upload notebook"
   - Select `Adaptive_FinTech_Colab.ipynb` from your computer

2. **Enable GPU or TPU**
   - Click "Runtime" → "Change runtime type"
   - Select "GPU" or "TPU" under Hardware accelerator
   - Click "Save"
   
   **Recommended:**
   - **GPU (T4/V100)**: Best for most users, easier setup
   - **TPU (v2/v3/v4/v5)**: Faster for large models, requires torch_xla

3. **Run All Cells**
   - Click "Runtime" → "Run all"
   - Or press `Ctrl+F9` (Windows/Linux) or `Cmd+F9` (Mac)

### Option 2: Open Directly from GitHub

If your project is on GitHub:
```
https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/Adaptive_FinTech_Colab.ipynb
```

### Option 3: Mount Google Drive

If you have the project in Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')

# Navigate to your project
%cd /content/drive/MyDrive/your-project-folder
```

## What the Notebook Does

1. **Checks GPU Availability** - Verifies CUDA and GPU are working
2. **Installs Dependencies** - All required packages (takes 2-3 minutes)
3. **Fetches Stock Data** - Using Yahoo Finance API
4. **Adds Technical Indicators** - RSI, MACD, Bollinger Bands, etc.
5. **Trains LSTM Model** - On GPU for faster training
6. **Makes Predictions** - Shows performance metrics
7. **Predicts Future Prices** - Next 5 days forecast

## Hardware Options on Colab

### GPU (Recommended for Beginners)
- **Free Access**: NVIDIA Tesla T4 or K80
- **No Extra Setup**: PyTorch + CUDA pre-installed
- **12GB RAM**: Sufficient for training
- **Speed**: 5-10x faster than CPU
- **Compatibility**: Works with all PyTorch code

### TPU (Advanced Users)
- **Free Access**: TPU v2/v3 (Colab Free), v4/v5 (Colab Pro+)
- **Setup Required**: Auto-installs torch_xla when detected
- **High Memory**: 128GB+ HBM per TPU
- **Speed**: 10-20x faster than GPU for large batch sizes
- **Latest**: TPU v5 is Google's 2023 release with best performance
- **Note**: Requires `xm.mark_step()` calls in training loop

## Symbols You Can Try

Change the `symbol` variable to:
- **Stocks**: `AAPL`, `GOOGL`, `TSLA`, `MSFT`, `AMZN`, `META`
- **Crypto**: `BTC-USD`, `ETH-USD`, `DOGE-USD`
- **Indices**: `^GSPC` (S&P 500), `^DJI` (Dow Jones)

## Troubleshooting

### GPU/TPU Not Available
```
Runtime → Change runtime type → Hardware accelerator → GPU/TPU → Save
```

**Note**: TPU availability is limited on free tier. If TPU doesn't work, use GPU instead.

### Out of Memory
```python
# Reduce batch size
batch_size = 16  # Instead of 32

# Or reduce sequence length
sequence_length = 10  # Instead of 20
```

### Package Installation Fails
```python
# Restart runtime
Runtime → Restart runtime

# Then run installation cells again
```

## Saving Your Work

### Option 1: Save to Google Drive
```python
# Save model to Drive
torch.save(model, '/content/drive/MyDrive/my_model.pth')
```

### Option 2: Download Locally
- Click folder icon (📁) on left
- Right-click file
- Select "Download"

### Option 3: Save Notebook
- File → Save a copy in Drive
- Or: File → Download → Download .ipynb

## Running Full System

For the complete system with all features:

1. Upload all project files to Colab:
```python
from google.colab import files

# Upload files
uploaded = files.upload()

# Or clone from GitHub
!git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
%cd YOUR_REPO
```

2. Install dependencies:
```bash
!pip install -r requirements.txt
```

3. Run main script:
```bash
!python main.py --symbols AAPL,GOOGL --mode train
```

## Free Tier Limits

Google Colab free tier:
- **Session Duration**: Up to 12 hours
- **Idle Timeout**: 90 minutes
- **Daily GPU Limit**: ~12 hours
- **Daily TPU Limit**: ~12 hours (may be less)
- **TPU Availability**: Not guaranteed, depends on capacity

💡 **Tips**: 
- Keep the tab active to avoid idle timeout
- TPU v5 is usually only available in Colab Pro+
- GPU is more reliable for free tier users

## Colab Pro (Optional)

For extended usage:
- **Colab Pro**: $9.99/month
  - Longer runtimes (24 hours)
  - Better GPUs (V100, A100)
  - TPU v3 access
  - More RAM (up to 52GB)
  - Priority access
  
- **Colab Pro+**: $49.99/month
  - Even longer runtimes
  - Premium GPUs (A100)
  - **TPU v5 access** 🚀
  - High RAM (up to 128GB)
  - Background execution

## Need Help?

- 📧 Issues with the notebook? Check the project README
- 💬 Google Colab FAQ: https://research.google.com/colaboratory/faq.html
- 🔧 PyTorch Docs: https://pytorch.org/docs/stable/index.html

---

## Example Session

```python
# 1. Check GPU
import torch
print(f"CUDA: {torch.cuda.is_available()}")  # Should be True

# 2. Install packages (takes 2-3 min)
# Run the installation cell

# 3. Fetch data
symbol = 'AAPL'  # Try TSLA, GOOGL, BTC-USD, etc.

# 4. Train model (takes 1-2 min on GPU)
# Watch the loss decrease!

# 5. See predictions
# Get next 5 day forecast

# 6. Download model
# Click folder icon → right-click → download
```

Enjoy forecasting! 🚀📈

