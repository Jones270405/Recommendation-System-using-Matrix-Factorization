# Task 4: Movie Recommendation System  
**Machine Learning Internship – EliteTech**

---

## Overview
This project is part of **Task 4** of the **Machine Learning Internship at EliteTech**.  
The objective of this task is to design and implement a **Movie Recommendation System** using **Collaborative Filtering techniques** and deploy it as an **interactive web application** using **Streamlit**.

---

## Dataset
- **Name:** MovieLens Dataset (ml-latest-small)  
- **Format:** CSV files  

### Description
The dataset consists of user ratings for movies along with movie metadata such as titles and genres.  
It is a widely used benchmark dataset for building and evaluating recommendation systems.

---

## Problem Statement
To build a **Recommendation System** that analyzes user-movie interaction data and recommends relevant movies to users based on their historical preferences.

---

## 🛠 Tools & Technologies Used
- **Python**
- **Streamlit**
- **Jupyter Notebook**

### Libraries
- `pandas`
- `numpy`
- `scikit-learn`
- `scipy`
- `matplotlib`

---

## Recommendation Technique Used
- **Collaborative Filtering**
- **Matrix Factorization using Truncated SVD**
- Sparse **User-Item Interaction Matrix**
- Latent feature extraction for users and movies
- Rating prediction based on learned preference vectors

---

## Workflow
1. Loaded and explored the MovieLens dataset  
2. Created a user-item interaction matrix  
3. Converted data into a memory-efficient sparse matrix  
4. Applied **Truncated SVD** for matrix factorization  
5. Predicted missing ratings for users  
6. Generated **Top-N movie recommendations**  
7. Evaluated the model using performance metrics  
8. Built an interactive **Streamlit web application**  

---

## Results
- The recommendation system produced **personalized movie suggestions**  
- **Matrix Factorization** effectively captured user preferences  
- The model achieved reasonable accuracy based on evaluation metrics  
- Streamlit interface enabled easy interaction and visualization  

---

## Evaluation Metrics
The recommendation model was evaluated using:
- **RMSE (Root Mean Squared Error)**
- **MAE (Mean Absolute Error)**  

Evaluation was performed on a sampled subset of data to ensure computational efficiency.


---

## Key Learnings
- Understanding **Collaborative Filtering** concepts  
- Implementing **Matrix Factorization (SVD)**  
- Working with sparse matrices for large datasets  
- Building and deploying ML applications using **Streamlit**  
- Evaluating recommendation systems using RMSE and MAE  

---

## Conclusion
This task enhanced my understanding of **Recommendation Systems** and provided hands-on experience in building a real-world, interactive machine learning application using **Collaborative Filtering and Matrix Factorization**.

---
