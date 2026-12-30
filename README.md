Code Documentation / README


Experiment Report: Epilepsy EEG Signal Classification Based on SVM and Random Forest


Student ID:   2315105027  
Name:      Wang Mengqi  
Class:      Integrated Class 2 
Date:        2026.12.30   

Department of Electronic Engineering, Huaqiao University



Repository Structure
├── data
├── Epileptic Seizure Recognition.csv 	# Dataset
├── figure
├── confusion_matrix.png 				# Confusion matrix plot
└── model_compare.png 				# Accuracy comparison plot
├── main.py								#Main code
├── requirements.txt						# Python dependencies
├── README.md							# Project instruction

Environment Requirements
Python 3.10 (a conda or virtual environment is recommended).
Operating system: Windows / macOS / Linux.
Dependencies listed in requirements.txt: numpy, pandas, scipy, scikit-learn, matplotlib, pywavelets.

Installation
Create and activate a virtual environment, then install the packages:
conda create -n bmsp python=3.10 
conda activate bmsp 
pip install -r requirements.txt

How to Run
1.Ensure the dataset file is placed in the data folder
2.Run the main script:
python main.py
3.After execution, evaluation results and plots will be saved into the figures folder

Model Introduction
Support Vector Machine (SVM): A supervised classifier for high-dimensional EEG features.
 Random Forest: Ensemble tree-based classifier, robust against overfitting.

Output
Classification accuracy of each model
Confusion matrix
Accuracy comparison plot of two models

GitHub Repository Link
https://github.com/0124kingbulibuli/improved-meme.git

