# Two-Tower Neural Book Recommendation System

## Project Overview

This project builds a book recommendation system using a neural collaborative filtering system. The model predicts how a user may rate a book based on user rating behaviour and book-level rating statistics.

The project is inspired by neural collaborative recommendation system concepts where separate neural networks are used to learn representations for users and items. In this case:

* The user tower learns from user rating behaviour.
* The book tower learns from book rating statistics.
* The two learned vectors are compared using a dot product to predict a rating.

This project also includes a similar-books retrieval step using learned book embeddings.

---

## Type of Recommendation System

This is best described as a:

```text
Neural Collaborative Filtering (NCF) model system using user and book rating statistics
```

It is not a pure content-based recommender because it does not deeply use book content such as genre, description, or full text. Instead, it uses statistical features such as:

* User average rating
* User rating count
* Book average rating
* Book rating count
* Book publication year

Because of this, it can also be described as a:

```text
Popularity-aware neural collaborative recommender
```

or

```text
Statistical neural collaborative recommendation system
```

---

## Dataset

The project uses the Book-Crossing dataset from kaggle.
[Kaggle DATASET](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset)

[text](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset/data)

The main files used are:

* `Books.csv`
* `Ratings.csv`
* `Users.csv`

### Books Dataset

The book dataset contains information such as:

* ISBN
* Book title
* Book author
* Year of publication
* Publisher
* Image URLs

### Ratings Dataset

The ratings dataset contains:

* User ID
* ISBN
* Book rating

The rating values are from 0 to 10. In this project, ratings greater than 0 are used as explicit ratings, while 0 ratings are removed because they usually represent implicit feedback rather than actual user ratings.

---

## Project Objectives

The main objectives of this project are to:

* Build a neural collaborative recommendation system for books.
* Prepare user and book statistical features.
* Train a two-tower neural network to predict ratings.
* Generate book recommendations for a user profile.
* Retrieve books that are statistically similar using learned book embeddings.
* Understand how neural user and item representations work in recommender systems.

---

## Data Preparation

### 1. Removing Implicit Ratings

The dataset contains ratings with value 0. These are removed because they do not represent clear user preference scores.

```python
Ratings = Ratings[Ratings['Book-Rating'] > 0]
```

This keeps only explicit ratings.

---

### 2. Filtering Active Users and Popular Books

To reduce sparsity, the project keeps:

* Users who have rated at least 50 books.
* Books that have received at least 5 ratings.

This helps the model learn from users and books with enough rating history.

---

### 3. Merging Books and Ratings

The ratings data is merged with the books data using the ISBN column.

This gives a combined dataset containing:

* User ID
* ISBN
* Book rating
* Book title
* Book author
* Year of publication
* Publisher

---

## Feature Engineering

The project creates two main groups of features.

### User Features

The user features are:

```text
user_avg_rating
user_rating_count
```

These describe how the user usually rates books.

For example:

```text
user_avg_rating = 8.5
user_rating_count = 80
```

This means the user has rated many books and usually gives high ratings.

---

### Book Features

The book features are:

```text
book_avg_rating
book_rating_count
book_year
```

These describe the book based on rating behaviour and publication year.

For example:

```text
book_avg_rating = 7.9
book_rating_count = 120
book_year = 1999
```

This means the book is generally rated well, has many ratings, and was published in 1999.

---

## Train-Test Split

The dataset is split into training and testing sets.

```python
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)
```

The user and book statistics are created from the training set to reduce data leakage.

This is important because the model should not use information from the test set while learning.

---

## Model Architecture

The model uses a two-tower neural network.

### User Tower

The user tower receives user features and learns a user vector.

```text
user features → Dense layers → user embedding
```

### Book Tower

The book tower receives book features and learns a book vector.

```text
book features → Dense layers → book embedding
```

### Dot Product

The user embedding and book embedding are normalized and compared using a dot product.

```text
normalized user vector · normalized book vector → predicted rating
```

The model learns whether a user’s rating behaviour matches the statistical profile of a book.

---

## Simplified Model Flow

```text
User Features ──→ User Neural Network ──→ User Vector ──┐
                                                         ├── Dot Product → Predicted Rating
Book Features ──→ Book Neural Network ──→ Book Vector ──┘
```

---

## Model Evaluation

The model is evaluated using:

* Mean Absolute Error
* Root Mean Squared Error

The model achieved approximately:

```text
MAE  ≈ 1.17
RMSE ≈ 1.51
```

Since the rating scale is from 1 to 10, this means the model is wrong by about 1.17 rating points on average.

For a beginner-level neural recommender using limited statistical features, this is a reasonable result.

---

## Recommendation Function

The project includes a function that recommends books based on a user profile.

Example:

```python
recommend_books(user_avg_rating=8.5, user_rating_count=80)
```

This function creates a user profile, pairs it with available books, predicts ratings, and returns the top recommended books.

The recommendation is based on:

* The user’s rating behaviour
* The book’s rating statistics
* The learned neural representation of both

---

## Similar Books Retrieval

The project also includes a retrieval step.

After training, the book tower is reused to create learned book embeddings.

```text
book features → book neural network → book embedding
```

Books with similar embeddings are considered similar.

This allows the system to find books that are statistically similar to a selected book.

---

## Retrieval vs Ranking

This project demonstrates two recommendation system ideas:

| Concept   | Meaning                                                |
| --------- | ------------------------------------------------------ |
| Ranking   | Predict ratings and sort books for a user              |
| Retrieval | Find books similar to a selected book using embeddings |

### Ranking

Ranking answers:

```text
Which books should be recommended first to this user?
```

### Retrieval

Retrieval answers:

```text
Which books are similar to this selected book?
```

---

## Strengths of the Project

This project shows how to:

* Clean and prepare a book ratings dataset.
* Remove implicit ratings.
* Handle sparse recommendation data.
* Create user-level and book-level statistical features.
* Build a two-tower neural network.
* Predict book ratings.
* Generate book recommendations.
* Retrieve similar books using learned embeddings.
* Understand the role of user and item vectors in recommender systems.

---

## Limitations

The current model does not deeply use book content. It mainly uses rating statistics.

This means it may not fully understand the actual content or meaning of a book.

For example, the model may not know whether a book is:

* Fantasy
* Romance
* Children’s literature
* Historical fiction
* Science fiction
* Self-help

It may recommend or retrieve books based on similar rating statistics rather than true topic similarity.

Because of this, the similar-books output may sometimes include books that are statistically similar but not semantically similar.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* TensorFlow
* Keras
* Jupyter Notebook

---

## How to Run the Project

1. Clone the repository.

```bash
git clone https://github.com/your-username/your-repository-name.git
```

2. Open the notebook.

```bash
jupyter notebook content.ipynb
```

3. Install the required libraries if needed.

```bash
pip install pandas numpy scikit-learn tensorflow
```

4. Run the notebook cells from top to bottom.


---

## Conclusion

This project demonstrates a neural two-tower book collaborative recommendation system using user and book rating statistics. The model learns separate representations for users and books, predicts ratings, recommends books, and retrieves statistically similar books through learned embeddings.
