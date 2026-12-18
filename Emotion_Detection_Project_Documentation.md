# Emotion Detection NLP Project

## Project Documentation, Current Status, and Next-Phase Plan

**Project type:** Small Natural Language Processing (NLP) / Machine
Learning project\
**Task:** Six-class emotion classification from user-written text\
**Current stage:** Model training, evaluation, and export completed;
application development is next\
**Planned application:** React frontend + Python FastAPI backend

------------------------------------------------------------------------

## 1. Project Overview

The goal of this project is to build an application that accepts a
sentence from a user and predicts the emotion expressed in that text.

For example, a user may enter:

> I am feeling extremely happy today!

The model predicts **joy** and returns a score for each of the six
supported emotion classes.

The project has two main parts:

1.  **Machine learning component:** Prepare text data, convert text into
    numerical features, train and evaluate classification models, and
    export the selected model.
2.  **Application component:** Build an API with FastAPI and a user
    interface with React so users can submit text and view predictions.

This is intended as a small educational/portfolio project. The selected
approach prioritizes understandable methods, reasonable performance, and
easy deployment rather than unnecessary model complexity.

## 2. Supported Emotion Classes

The model classifies text into six categories:

  -----------------------------------------------------------------------
  Emotion                             Meaning
  ----------------------------------- -----------------------------------
  sadness                             Text expressing sadness, grief,
                                      disappointment, or unhappiness

  anger                               Text expressing anger, frustration,
                                      or irritation

  love                                Text expressing affection, care, or
                                      romantic feelings

  surprise                            Text expressing astonishment or an
                                      unexpected reaction

  fear                                Text expressing fear, worry,
                                      anxiety, or feeling threatened

  joy                                 Text expressing happiness,
                                      excitement, or pleasure
  -----------------------------------------------------------------------

The model must choose one of these classes as its predicted label. It
can also return a score for each class.

## 3. Dataset and Preparation

The project uses a labelled text dataset containing six emotion classes.

The dataset was loaded into a Pandas DataFrame with two columns:

-   `text`: the input sentence or text.
-   `emotion`: the correct emotion label.

The dataset information recorded during the notebook work:

-   Total examples: approximately **16,000**
-   Training examples: **12,800**
-   Test examples: **3,200**
-   Missing values: none were reported in the initial dataset check.

A train/test split was used so the models could be trained on one
portion of the data and evaluated on another.

**Important evaluation note:** The test set was checked multiple times
during model comparison and experimentation. As a result, the reported
test metrics are useful for project development, but they should not be
described as a completely untouched, independent final estimate. If a
more rigorous final evaluation is required, create a new holdout set or
use nested cross-validation before making strong performance claims.

## 4. Text Feature Extraction: TF-IDF

Machine learning models generally require numerical input. Raw sentences
therefore need to be converted into numerical features.

This project uses **TF-IDF (Term Frequency--Inverse Document
Frequency)**.

TF-IDF assigns numerical importance values to terms based on how
frequently they occur in a text and how informative they are across the
dataset.

Two TF-IDF representations are combined:

### 4.1 Word-level TF-IDF

The word vectorizer uses:

-   `analyzer='word'`
-   `ngram_range=(1, 2)` --- considers individual words and pairs of
    consecutive words.
-   `min_df=2` --- ignores terms appearing in fewer than two documents.
-   `max_df=0.98` --- ignores terms appearing in more than 98% of
    documents.
-   `sublinear_tf=True` --- applies a dampened term-frequency scaling.
-   `strip_accents='unicode'` --- normalizes accents.

Word features can capture useful phrases and word combinations.

### 4.2 Character-level TF-IDF

The character vectorizer uses:

-   `analyzer='char'`
-   `ngram_range=(3, 5)` --- considers character sequences of lengths
    three to five.
-   `min_df=2`
-   `max_features=200000`
-   `sublinear_tf=True`

Character features can help recognize word fragments, spelling
variations, and patterns that word-level features may miss.

### 4.3 Combining the features

Scikit-learn's `FeatureUnion` combines the word-level and
character-level TF-IDF outputs into one feature representation.

The model pipeline places feature extraction and classification
together. This is useful because the vectorizers are fitted as part of
the training pipeline rather than being independently fitted on
evaluation text.

**Conceptual flow:**

``` text
Input text
   |
   +--> Word-level TF-IDF -----+
   |                           |
   +--> Character-level TF-IDF +--> Combined features
                                      |
                                      v
                                Classifier
                                      |
                                      v
                              Predicted emotion
```

## 5. Models Experimented With

Several traditional machine learning classifiers were compared.

  -----------------------------------------------------------------------
  Model                               Role / observation
  ----------------------------------- -----------------------------------
  LinearSVC                           Strong text-classification baseline

  SGDClassifier                       Efficient linear classifier;
                                      selected as the basis of the final
                                      model

  RidgeClassifier                     Another linear classification
                                      approach

  ComplementNB                        Naive Bayes method suitable for
                                      some imbalanced text-classification
                                      tasks

  LogisticRegression                  Initial comparison model

  XGBoost / LightGBM                  Considered, but training with the
                                      sparse TF-IDF representation was
                                      too slow for this small project;
                                      not retained
  -----------------------------------------------------------------------

The experiments showed that a relatively simple linear model performed
well. A transformer model such as DistilBERT was discussed, but it was
not selected because it would add training, hardware, and deployment
complexity that is not necessary for the current project scope.

## 6. Selected Classifier: SGDClassifier

The selected classifier is Scikit-learn's **SGDClassifier** configured
with a hinge loss.

Key settings used in the model:

``` python
SGDClassifier(
    loss='hinge',
    max_iter=2000,
    tol=1e-3,
    class_weight='balanced',
    random_state=42
)
```

### What these settings mean

-   `loss='hinge'`: uses a hinge-loss objective, commonly associated
    with linear Support Vector Machine-style classification.
-   `max_iter=2000`: allows up to 2,000 training iterations.
-   `tol=1e-3`: provides a stopping tolerance for convergence.
-   `class_weight='balanced'`: adjusts class weights inversely according
    to class frequency to help with uneven class distributions.
-   `random_state=42`: makes the randomized parts of training
    reproducible.

### Why class balancing was used

Some emotion categories have fewer training examples than others.
Without class weighting, a model may favor more common categories.

The balanced version improved the macro F1 score in cross-validation
compared with the unweighted SGD version in the experiments recorded in
the notebook. It also improved recall for some less frequent classes,
especially `love`.

## 7. Model Evaluation and Results

The project used several evaluation metrics.

-   **Accuracy:** The proportion of all predictions that were correct.
-   **Precision:** Of the examples predicted as a particular emotion,
    how many were correct.
-   **Recall:** Of the examples that truly belong to an emotion, how
    many the model found.
-   **F1 score:** A combined measure of precision and recall.
-   **Macro F1:** Calculates F1 separately for each class and averages
    the class scores equally. This is useful when classes are
    imbalanced.

### 7.1 Main comparison

Recorded held-out test results for the candidate models:

  Model               Accuracy   Macro F1
  ----------------- ---------- ----------
  SGDClassifier         88.72%     85.40%
  LinearSVC             88.41%     85.18%
  RidgeClassifier       88.13%     84.77%

### 7.2 Balanced SGD result

The class-weighted SGD model produced:

-   **Accuracy:** 88.75%
-   **Macro F1:** 85.82%
-   **Weighted F1:** 88.85%

The class-level test report recorded in the notebook:

  Emotion      Precision   Recall   F1 score
  ---------- ----------- -------- ----------
  anger           86.96%   87.96%     87.46%
  fear            85.61%   89.15%     87.34%
  joy             92.32%   88.62%     90.43%
  love            73.29%   86.21%     79.23%
  sadness         93.71%   91.00%     92.33%
  surprise        77.12%   79.13%     78.11%

The `love` and `surprise` classes are more challenging than some of the
other classes. This is useful to remember when testing the application
and explaining limitations.

### 7.3 Tuning

A GridSearchCV experiment searched several values of the SGD `alpha`
regularization parameter.

The best recorded value was:

``` text
alpha = 0.0001
```

This is the default alpha value for SGDClassifier, so the tuned model
retained the same setting as the earlier balanced SGD model. The search
did not produce a different final model configuration.

## 8. Probability Calibration

A normal `SGDClassifier` configured with `loss='hinge'` does not provide
`predict_proba()` directly.

To obtain probability-like class scores, the classifier was wrapped
using Scikit-learn's **CalibratedClassifierCV** with sigmoid
calibration:

``` python
CalibratedClassifierCV(
    estimator=best_balanced_model,
    method='sigmoid',
    cv=3
)
```

The calibrated model was fitted using the training data.

This allows the application to call:

``` python
model.predict(texts)
model.predict_proba(texts)
```

### Example prediction

Input:

``` text
I am feeling extremely happy today!
```

Recorded output:

  Emotion       Score
  ---------- --------
  anger         0.62%
  fear          0.79%
  joy          88.70%
  love          1.08%
  sadness       8.67%
  surprise      0.14%

Predicted emotion: **joy**

**Important:** These are calibrated model scores, not a guarantee that
the prediction is correct or that the sentence expresses only one
emotion. Calibration quality should ideally be assessed with metrics
such as log loss or Brier score and a reliability diagram. In the
frontend, label them as model scores or estimated probabilities, and
avoid presenting them as certainty.

## 9. Exported Model

The model was successfully exported from Google Colab using `joblib`.

The export folder is intended to contain:

``` text
saved_model/
├── emotion_model.pkl
└── emotion_labels.pkl
```

-   `emotion_model.pkl`: contains the calibrated model, including the
    TF-IDF feature extraction pipeline, classifier, and calibration
    components.
-   `emotion_labels.pkl`: contains the emotion class labels in the
    model's class order.

The model was reloaded from disk and tested successfully.

### Export verification

The reloaded model predicted `joy` for:

``` text
I am feeling extremely happy today!
```

It returned the same recorded score distribution, including
`joy: 88.70%`.

This confirms that the exported artifact can be loaded and used for
inference in the notebook environment.

### Compatibility and security

-   Use compatible versions of Python, scikit-learn, NumPy, and SciPy in
    the deployment environment. Pickle/joblib artifacts are not
    guaranteed to work across arbitrary library versions.
-   Record the training environment's package versions in a requirements
    file.
-   Only load model files from trusted sources. Joblib/pickle files can
    execute code when loaded.
-   Do not expose the model file as a public download endpoint in the
    application.

## 10. Planned Application Architecture

The planned application will have a React frontend and a FastAPI
backend.

``` text
+---------------------------+
|       React Frontend      |
|                           |
| Text input                |
| Predict button            |
| Emotion result            |
| Class score display       |
+-------------+-------------+
              |
              | HTTP request (JSON)
              v
+---------------------------+
|       FastAPI Backend     |
|                           |
| Validate input            |
| Load exported model       |
| Run prediction            |
| Return JSON response      |
+-------------+-------------+
              |
              v
+---------------------------+
|       Saved Model         |
|                           |
| TF-IDF word + char        |
| SGD classifier            |
| Calibration               |
+---------------------------+
```

### Example request

``` http
POST /predict
Content-Type: application/json
```

``` json
{
  "text": "I am feeling extremely happy today!"
}
```

### Example response

``` json
{
  "predicted_emotion": "joy",
  "scores": {
    "anger": 0.0062,
    "fear": 0.0079,
    "joy": 0.8870,
    "love": 0.0108,
    "sadness": 0.0867,
    "surprise": 0.0014
  }
}
```

The values in the example are decimal equivalents of the recorded
percentage scores. The backend should return numeric values; the
frontend can format them as percentages.

## 11. Next Development Phases

### Phase 1 --- Organize the project

Create a clean project directory and place the exported model files
inside the backend folder.

Suggested structure:

``` text
emotion-detection/
│
├── backend/
│   ├── main.py
│   ├── requirements.txt
│   └── saved_model/
│       ├── emotion_model.pkl
│       └── emotion_labels.pkl
│
├── frontend/
│   └── React application files
│
├── README.md
└── .gitignore
```

Do not commit large or sensitive files blindly. Decide whether the model
artifact should be stored in the repository or in a separate
model-storage location. Keep virtual environments, caches, secrets, and
unnecessary notebook outputs out of Git.

### Phase 2 --- Build the FastAPI backend

Tasks:

1.  Create a Python virtual environment.
2.  Install FastAPI, Uvicorn, joblib, and the compatible ML
    dependencies.
3.  Load the model once when the API starts, rather than reloading it
    for every request.
4.  Create a request schema that accepts a text string.
5.  Add a `/health` endpoint to confirm the backend is running.
6.  Add a `/predict` endpoint.
7.  Validate empty or excessively long input.
8.  Return the predicted emotion and all six class scores.
9.  Add appropriate error handling and test the API using Swagger UI at
    `/docs`.

### Phase 3 --- Build the React frontend

Tasks:

1.  Create a simple, responsive interface.
2.  Add a text area where the user can enter a sentence.
3.  Add a Predict button.
4.  Send the text to the FastAPI `/predict` endpoint.
5.  Show the predicted emotion clearly.
6.  Display all six scores using percentage labels or progress bars.
7.  Show loading and error states.
8.  Add a clear/reset action.
9.  Include a short explanation that this is an experimental educational
    model and predictions may be wrong.

### Phase 4 --- Connect and test both parts

Test the full flow:

1.  Start the FastAPI backend.
2.  Start the React frontend.
3.  Enter sample sentences for all six emotions.
4.  Confirm that the API returns valid JSON.
5.  Confirm that the frontend displays the correct response fields.
6.  Test empty input, long input, punctuation, spelling variations, and
    ambiguous sentences.
7.  Check browser console and backend logs for errors.

### Phase 5 --- Documentation and deployment

Once the local application works:

1.  Write setup instructions in the project README.
2.  Record dependency versions.
3.  Add screenshots or a short demo.
4.  Add a limitations section.
5.  Deploy the backend and frontend to suitable hosting services.
6.  Configure the frontend with the deployed API URL using an
    environment variable.
7.  Test the deployed application from a fresh browser session.

Deployment provider choices can be made later; first make sure the local
application works reliably.

## 12. Suggested Testing Sentences

Use a small set of varied sentences to check the application. These are
examples for functional testing, not a formal benchmark.

  Emotion to test   Example sentence
  ----------------- -----------------------------------------------
  joy               I am so happy about this wonderful news!
  sadness           I feel lonely and sad today.
  anger             I am extremely frustrated with what happened.
  love              I care about you more than words can explain.
  fear              I am scared of what might happen tomorrow.
  surprise          Wow, I never expected this to happen!

Also test ambiguous examples. For example, "I miss someone so much" may
express sadness, love, or both depending on context. The model is
required to choose one of its six classes, so it may not capture every
nuance.

## 13. Current Status Checklist

-   [x] Load and inspect the emotion dataset.
-   [x] Separate training and test data.
-   [x] Build word-level TF-IDF features.
-   [x] Build character-level TF-IDF features.
-   [x] Combine text features using FeatureUnion.
-   [x] Compare traditional machine learning classifiers.
-   [x] Select a balanced SGDClassifier.
-   [x] Tune the classifier's alpha parameter.
-   [x] Evaluate the selected model.
-   [x] Calibrate the model to obtain class probability scores.
-   [x] Export the calibrated model with joblib.
-   [x] Export the emotion labels.
-   [x] Reload and verify the exported model.
-   [ ] Organize the local backend project.
-   [ ] Build the FastAPI backend.
-   [ ] Test API endpoints.
-   [ ] Build the React frontend.
-   [ ] Connect React to FastAPI.
-   [ ] Test the complete application.
-   [ ] Write final project README and screenshots.
-   [ ] Deploy the application.

## 14. Important Project Limitations

1.  **Single-label prediction:** The model returns one main emotion even
    though real sentences can express multiple emotions.
2.  **Context limitations:** Short text can be ambiguous. The model only
    sees the text supplied and does not understand the full real-world
    situation.
3.  **Dataset limitations:** The model can only learn patterns
    represented in its training data. Different writing styles, slang,
    sarcasm, and spelling errors may reduce performance.
4.  **Score interpretation:** Calibrated scores are estimates, not
    guarantees of correctness.
5.  **Evaluation limitation:** The test set was reused during
    experimentation. Its reported score should be treated as a
    development result rather than a fully independent final estimate.
6.  **Not a psychological assessment:** This is an educational
    text-classification demo. It must not be used to diagnose mental
    health conditions or make high-stakes decisions about people.

## 15. Final Project Summary

This project uses a combined word-level and character-level TF-IDF
representation with a class-weighted SGDClassifier to classify text into
six emotions. A sigmoid-calibrated version of the classifier provides
class scores. The exported model has been reloaded and verified
successfully.

The machine learning phase is complete for the current small-project
scope. DistilBERT and further extensive model tuning are intentionally
deferred because they would increase complexity without being necessary
for the planned demonstration.

**The next practical milestone is to build and test the FastAPI backend,
then connect it to a React frontend.**

------------------------------------------------------------------------

*Documentation status: Updated after successful model export and reload
verification.*\
*Project metrics and configuration are based on the notebook results
recorded during development. Re-run the notebook if exact
reproducibility or a fresh final evaluation is required.*
