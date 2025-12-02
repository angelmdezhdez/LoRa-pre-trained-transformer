# **LoRa for Pre-Trained Transformer in Currency and Crypto Forecasting**  
_Implementation of Low-Rank Adaptation (LoRa) applied to a pre-trained Transformer model for forecasting currency exchange rates and cryptocurrency prices._

---

## **Overview**  
This project explores the application of **Low-Rank Adaptation (LoRa)** to a pre-trained Transformer model in the context of multivariate financial time-series forecasting. The model is evaluated on two tasks:

- Predicting cryptocurrency closing prices using historical sliding windows.
- Forecasting traditional currency exchange rates.

The project also includes a comparative study between:

- LoRa-based fine-tuning of the Transformer,
- And full fine-tuning of the same model.

Additionally, multiple temporal window sizes are tested to analyze their impact on predictive performance.

---

## **Key Features**  
- Pre-trained Transformer architecture adapted using LoRa for efficient fine-tuning.
- Comparative experiments against traditional full fine-tuning.
- Forecasting for:
  - Seven cryptocurrencies (BTC, ETH, BNB, XRP, ADA, SOL, DOT).
  - Selected currency exchange rates.
- Experimentation with multiple rank sizes for LoRa.
- Robust preprocessing pipeline including scaling, missing-value handling, and temporal alignment.
- Visual evaluation tools for forecasts, error metrics, and range-size comparisons.

---

## **Requirements**  
- Python >= 3.8  
- Libraries:  
  - `yfinance`
  - `pandas`
  - `numpy`
  - `tensorflow`
  - `scikit-learn`  
  - `matplotlib`  

---

## **Setup and Installation**  
Follow these steps to set up and run the project:  

1. Clone the repository:  
   ```bash
   git clone https://github.com/angelmdezhdez/LoRa-for-pre-trained-transformer.git