# Stock Market Sentiment Classification with an LSTM

**The opinion of the market, read from short messages.**

Investors publish more messages than a person can read. This project comes from the need to summarise that opinion automatically. Its main value is to label each message as positive or negative without manual reading, with an accuracy measured against a simple reference.

The project is a binary sentiment classifier. A single Python script cleans the text, trains a recurrent network (embedding layer and LSTM) and labels each message as positive or negative. A logged run reaches 77.9% test accuracy after 10 epochs, against 64.3% when every message is labelled as positive; 79.4% was recorded in 2024 without a log.

**Technologies:** Python, TensorFlow and Keras 2, scikit-learn, NLTK, pandas, Matplotlib, WordCloud.

<p align="center">
  <img src="media/model_accuracy.png" alt="Accuracy over ten epochs: training accuracy rises from 0.60 to 0.95, validation accuracy from 0.66 to 0.77" width="720">
</p>
<p align="center"><em>Original training run. The gap between the two curves shows overfitting from the fifth epoch.</em></p>

## Results

The test split contains 1,159 messages, 20% of the data.

| Evaluation | Test accuracy |
|---|---:|
| Majority-class baseline (always positive) | 64.3% (745/1,159) |
| Original run, August 2024, 10 epochs | 79.4% |
| Repeated run, December 2026, after 10 epochs | 77.9% |
| Same run after 20 and 30 epochs | 77.1%, 76.9% |

The original run used the first version of the script (commit `e5d12b5`), which trained once for 10 epochs; the rounds described below were added two days later, with the same model and data split. Its log was not kept; the result was recorded in an earlier version of this README. The [log of the repeated run](results/training_log_2026-12-24.txt) is in the repository. The script does not fix the random seed of the network, so results change between runs.

Validation accuracy in the original run was 76.5%, with a baseline of 66.2%, while training accuracy reached 95.5%. Training beyond ten epochs raises the test loss from 0.53 to 1.11 without improving accuracy.

## How it works

1. **Cleaning.** Text is converted to lower case; mentions, links, punctuation and NLTK English stop words are removed.
2. **Preparation.** The data are split 80/20. The tokenizer is fitted on the training part only (7,947 vocabulary entries) and sequences are padded or cut to 30 tokens.
3. **Model.** Embedding of 300 dimensions, LSTM with 100 units and dropout of 0.2, and one sigmoid output: 2.5 million parameters, trained with Adam and binary cross-entropy.
4. **Training.** Rounds of 10 epochs, up to three. If test accuracy is below 80%, the learning rate is reduced by 20% and training continues with the same weights.

`tokenizer.pickle` and `encoder.pickle` are the fitted tokenizer and label encoder. The trained network is not included because of its size.

## Getting started

Python 3.11 is required. Download `stock_data.csv` from the [Stock-Market Sentiment Dataset](https://www.kaggle.com/datasets/yash612/stockmarket-sentiment-dataset) on Kaggle and place it in the root of the repository.

```bash
git clone https://github.com/alanslzrr/Stock-Market-Sentiment-Analysis-RNN.git
cd Stock-Market-Sentiment-Analysis-RNN
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python Stock-Market-Sentiment-Analysis-RNN.py
```

The complete run took 90 seconds on a laptop CPU. It writes `best_model.hdf5` and overwrites the images in `media/` and the two pickle files.

## Limitations

- **The test split controls training.** The script uses test accuracy to decide whether to continue training, so there is no independent test set. A separate validation split should make that decision.
- **The reported model is not the saved one.** Test accuracy is measured with the weights of the last epoch, while `best_model.hdf5` stores the epoch with the best validation accuracy.
- **Example predictions do not run by default.** They require a test accuracy of 80%, which neither documented run reached. There is no separate inference script.
- The model classifies the tone of a message. It does not predict prices and was not evaluated for trading.

## Data and licence

The dataset contains 5,791 messages collected from Twitter: 3,685 positive and 2,106 negative. It belongs to its authors and is not included here. Its vocabulary matches the saved tokenizer exactly, which confirms that it is the data used in 2024.

Developed by Alan Salazar in 2024. The code is released under the [MIT License](LICENSE), which does not cover the dataset.
