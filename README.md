# Human Activity Recognition with SVM and PCA

Recognises six activities, such as walking upstairs or sitting, from smartphone motion data. It compares three SVM kernels and two ways of scaling the data, with and without PCA.

## Results

Test set: 2,947 windows from 9 people who are not in the training data.

| Scaling | Kernel | All 561 features | With PCA |
| --- | --- | ---: | ---: |
| Min-max | Linear | 96.3% | 94.4% |
| Min-max | RBF | 95.6% | 93.9% |
| Min-max | Polynomial | **95.1%** | 93.5% |
| Z-score | Linear | 96.2% | 93.0% |
| Z-score | RBF | 95.5% | 93.8% |
| Z-score | Polynomial | 93.8% | 92.6% |

**The model to quote is the polynomial SVM with min-max scaling: 95.1% accuracy and 95.1% macro F1.** It had the best cross-validation score. The linear model did better on the test set, but choosing it for that reason would use the test data twice.

PCA cut 561 features to 67 with min-max scaling and 102 with z-scores, keeping 95% of the variance. It cost 1 to 3 points of accuracy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/confusion-dark.png">
  <img src="results/confusion-light.png" width="620" alt="Confusion matrix of the selected model. Most errors are between sitting and standing, and between the walking activities.">
</picture>

Most mistakes are between sitting and standing, where the phone barely moves, and between walking on the flat and on stairs. Lying down was never missed.

### It depends on the person

| Person | 24 | 13 | 2 | 12 | 4 | 18 | 20 | 10 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 100% | 99% | 98% | 98% | 97% | 96% | 95% | 86% | 86% |

Two of the nine people were much harder to recognise than the rest. With so few people, 95.1% is a rough figure: resampling the nine people gives a 95% interval of about 92% to 98%.

## Method

- **People are kept apart.** Settings are tuned by cross-validation in which each person appears in one fold only. A random split would put the same person on both sides and make the scores look better than they are.
- **The person's number is not a feature.** The data file has a `subject` column. It is used for splitting and is removed before training.
- **Scaling and PCA are fitted inside each fold**, so nothing leaks from the validation part.

## Run it

Python 3.10 or newer.

1. Download the [Kaggle version of the dataset](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) and put `train.csv` and `test.csv` in `data/`.
2. Run:

```bash
pip install -r requirements.txt
python har.py --data data          # a few minutes on 4 cores
python plot_confusion.py
```

All scores and chosen settings are in [`results/results.csv`](results/results.csv), and the accuracy for each person is in [`results/per_person.csv`](results/per_person.csv).

## Data

Anguita, Ghio, Oneto, Parra and Reyes-Ortiz, [*Human Activity Recognition Using Smartphones*](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), UCI Machine Learning Repository. 30 people wore a phone on the waist. The data is not included here.

## License

The code is under the [MIT License](LICENSE). The dataset has its own terms.
