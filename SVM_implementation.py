import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
df = pd.read_csv('/Users/tanay/Desktop/hepatitis.csv')
df = df.replace('?', 0)
df = df.astype('float')
df.drop(columns = ['ID'] , inplace = True)
X = df.iloc[:,1:]
Y = df.iloc[:,0]
Y = np.where(Y == 1, -1, 1) 
Xtrain , Xtest , Ytrain , Ytest = train_test_split(X, Y , test_size = 0.2 , random_state=42)
scaler = StandardScaler()
Xtrain = scaler.fit_transform(Xtrain)
Xtest  = scaler.transform(Xtest)


class SVM:
    def __init__(self , alpha=0.0001, gamma = 0.2, lam = 0.001, epochs=100):
        self.alpha = alpha      # learning rate
        self.gamma = gamma      # kernel parameter
        self.epochs = epochs
        self.beta = None
        self.Xtrain = None 
        self.Ytrain = None 
        self.lam = lam 
        return 
    
    def kernel(self , x , z):
        return np.exp(-self.gamma*np.dot(x - z, x - z))
    
    def fit(self , Xtrain , Ytrain):
        self.Xtrain = Xtrain
        self.Ytrain = Ytrain
        m , n = Xtrain.shape
        self.beta = np.zeros(m)
        K = np.zeros((m, m))
        for i in range(m):
            for j in range(m):
                K[i][j] = self.kernel(Xtrain[i],Xtrain[j])
        
        for _ in range(self.epochs):
            for i in range(m):
                yhat =np.dot(self.beta, K[i])
                self.beta[i] += self.alpha * (Ytrain[i] - yhat ) - self.lam * (K @ self.beta)[i]
                
        return
                
    def predict(self , Xtest):
        Ypred = np.zeros(Xtest.shape[0])
        for i in range(Xtest.shape[0]):
            s = 0 
            for j in range(self.Xtrain.shape[0]):
                s += self.beta[j] * self.kernel(self.Xtrain[j], Xtest[i])
            Ypred[i] = np.sign(s)

        return Ypred
    

s = SVM()
s.fit(Xtrain , Ytrain)
ypred = s.predict(Xtest)     
accuracy = np.mean(ypred == Ytest)
print("Accuracy:", accuracy)
ypred
plt.scatter(df['steroid'] , df['target'])
