import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets

from sklearn.decomposition import PCA

# a) 

def em_for_diag_gmm(X, K, max_iter=500):
    n, d = X.shape

    # After some thinking + reserach, I thought this was a reasonable way to
    # initialize the vectors. 

    # Initialize the mixing weights to be equal to start
    pi = np.ones(K) / K

    # Initialize the means to be a random sample of the data
    rng = np.random.default_rng()
    indices = rng.choice(n, K, replace=False)
    mu = X[indices]

    # Set initial variances to all ones for simplicity
    Sigma = np.tile(np.ones(d), (K, 1))

    # Array of log likelihoods
    l = []

    # Initialize r for responsibilities
    r = np.zeros((n, K))

    # Following the pseudocode given in the assignment
    for iter in range(max_iter):
        # E-step
        for k in range(K):
            for i in range(n):
                r[i, k] = pi[k] * np.prod(1 / np.sqrt(Sigma[k])) * np.exp(-0.5 * np.sum((X[i] - mu[k]) ** 2 / Sigma[k]))
            

        # Line 4 of the 
        # This can hit 0 so we set a min value to avoid log(0)
        r_i = np.maximum(np.sum(r, axis=1), 1e-12)
    

        # Line 5 of the pseudcode
        r = r / r_i[:, np.newaxis]
        

        #  Compute negative log likelihood (line 6)
        l.append(-np.sum(np.log(r_i)))

        # Check for convergence (line 7)
        if (iter > 1 and abs(l[iter] - l[iter - 1]) <= 1e-5 * abs(l[iter])):
            break

        # M-step (line 9-11)
        for k in range(K):
            r_k = np.maximum(np.sum(r[:, k]), 1e-12)
            pi[k] = r_k / n
            # Doing r[:, k][:, np.newaxis] to add dimension for multiplication
            mu[k] = np.sum(r[:, k][:, np.newaxis] * X, axis=0) / r_k
            Sigma[k] = np.sum(r[:, k][:, np.newaxis] * (X - mu[k]) ** 2, axis=0) / r_k
            # Variance can hit 0 so we set a minimum value to avoid Nans (as mentioned in the assignment)
            Sigma[k] = np.maximum(Sigma[k], 1e-12)
        
    # Return the parameters and the log likelihoods
    return pi, mu, Sigma, l

# b)

def train_and_test_model(train_x, train_y, test_x, test_y, K):
    # Train the data
    digit_models = []


    for d in range(10):
        print(f"Training model for digit {d}")
        # Create a mask for the current digit
        digit_mask = (train_y == d)

        # Use K=5 as mentioned in the assignment
        pi_d, mu_d, Sigma_d, l_d = em_for_diag_gmm(train_x[digit_mask], K)

        # Append the model to the list
        digit_models.append((pi_d, mu_d, Sigma_d))

    print("Testing the data")
    # Test the data
    test_scores = np.zeros((test_x.shape[0], 10))
    n_train = train_y.shape[0]

    # Calculate Pr(Y=c) for each class
    p_y_c = np.zeros(10)
    for d in range(10):
        p_y_c[d] = train_y[train_y == d].shape[0] / n_train

    n = test_x.shape[0]
    # Calculate p(X=x | Y=c) * Pr(Y=c) for each class
    for d in range(10):
        digit_mask = (train_y == d)

        # Calculate p(X=x | Y=c) using the GMM: sum(pi * N(mu, sigma, x))
        # This tells us how likely it is that image x belongs to the model for class 
        pi_d, mu_d, Sigma_d = digit_models[d]
        for i in range(n):
            p_x_given_y = 0
            for k in range(K):
                p_x_given_y += pi_d[k] * np.prod(1 / np.sqrt(Sigma_d[k])) * np.exp(-0.5 * np.sum((test_x[i] - mu_d[k]) ** 2 / Sigma_d[k]))

            test_scores[i, d] = p_x_given_y * p_y_c[d]


    # Classify the test data
    y_pred = np.argmax(test_scores, axis=1)
    # Calculate the test error
    test_error = np.mean(y_pred != test_y)

    return test_error


if __name__ == "__main__":
    # Part a) Uncomment this part to run the code for part a)
    # X = np.loadtxt("./data/gmm_dataset.csv", delimiter=",")
    # K = 10
    
    # log_likelihoods = []
    # for k in range(1, K + 1):
    #     print(f"Training model for K = {k}")
    #     # Train
    #     pi, mu, Sigma, l = em_for_diag_gmm(X, k)
    #     # Append the negative log likelihoods for plotting
    #     log_likelihoods.append(l[-1])


    #     # Report on the chosen value of k
    #     if (k == 5):
    #         print(f"K = {k}:")
    #         print(f"Negative log likelihood: {l[-1]}")
    #         # Print in order of ascending mixing weights
    #         indx = np.argsort(pi)
    #         print(f"Mixing weights:\n{pi[indx]}")
    #         print(f"Mean vectors:\n{mu[indx]}")
    #         print(f"Covariance diagonal vectors:\n{Sigma[indx]}")

    # # Plot k on the x-axis and the negative log likelihood on the y-axis
    # plt.plot(range(1, K + 1), log_likelihoods)
    # plt.xlabel('K')
    # plt.ylabel('Negative log likelihood')
    # plt.title('Negative log likelihood vs K')
    # plt.show()

    # b)
    K = 5

    # Load the MINST dataset into numpy arrays (also need the right dimensions)

    # Load the training and test dataset
    train_dataset = datasets.MNIST(root='./data', train=True, download=True)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True)

    # Load the data into numpy arrays
    train_x = train_dataset.data.numpy()
    train_y = train_dataset.targets.numpy()

    test_x = test_dataset.data.numpy()
    test_y = test_dataset.targets.numpy()

    # Currently data is in the shape of (Num images, 28, 28), so we flatten it to (Num images, 784)
    # Here train_x.shape[0] is the number of images
    # Also, each RGB value is a range from 0-255, dividing by 255 will just make numbers smaller
    # which is much needed when working with this many images
    train_x = train_x.reshape(train_x.shape[0], -1) / 255
    test_x = test_x.reshape(test_x.shape[0], -1) / 255

    # Perform PCA to reduce the dimensionality of the data
    # The hint in the assignment was very helpful, and I needed to do this
    # to get my implementation to work. 784 dimnensions was just too many and my 
    # product would just blow up when calculating the responsibility matrix
    pca = PCA(n_components=100)
    pca.fit(train_x)
    train_x = pca.transform(train_x)
    test_x = pca.transform(test_x)

    # Loop through and get the test error for each k
    test_errors = []
    for K in range(1,11):
        test_error = train_and_test_model(train_x, train_y, test_x, test_y, K)
        test_errors.append(test_error)

    # Plot the test errors
    plt.plot(range(1,11), test_errors)
    plt.xlabel('K')
    plt.ylabel('Test Error')
    plt.title('Test Error vs K')
    plt.show()




