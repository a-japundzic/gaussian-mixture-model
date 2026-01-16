# gaussian-mixture-model
Gaussian Mixture Model (GMM) for classifying MNIST

A Gaussian Mixture Model assumes data is generated from a mixture of K Guassian Distributions. In other words, a GMM learns K Gaussian distributions whose weighted combination models the data distribution.

In this case, for MNIST, we learn 10 gaussian distributions (one for each number). When giving an image, it returns a list of K probabilites which represent the probability the image belongs to each gaussian distribution. The highest probability is the number classification. 

Results:

<img width="638" height="477" alt="image" src="https://github.com/user-attachments/assets/f1eaddd0-bf9f-43c8-8439-4c0b47a0cecf" />
