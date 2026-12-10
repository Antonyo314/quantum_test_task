import random
from abc import ABC, abstractmethod

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn


class DigitClassificationInterface(ABC):
    @abstractmethod
    def predict(self, x) -> int:
        pass


class CNNModel(DigitClassificationInterface):
    # input: tensor 28x28x1

    def __init__(self):
        # weights are random
        self.model = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(8 * 13 * 13, 10),
        )

    def predict(self, x: torch.Tensor) -> int:
        # 28x28x1 -> 1x1x28x28
        x = x.permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            output = self.model(x)
        return int(output.argmax())


class RandomForestModel(DigitClassificationInterface):
    # input: 1-d numpy array of length 784

    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=10)
        # model is not trained, fit on random data
        self.model.fit(np.random.rand(100, 784), np.arange(100) % 10)

    def predict(self, x: np.ndarray) -> int:
        return int(self.model.predict([x])[0])


class RandomModel(DigitClassificationInterface):
    # input: 10x10 numpy array, center crop of the image

    def predict(self, x: np.ndarray) -> int:
        return random.randint(0, 9)


class DigitClassifier:
    def __init__(self, algorithm: str):
        self.algorithm = algorithm
        if algorithm == "cnn":
            self.model = CNNModel()
        elif algorithm == "rf":
            self.model = RandomForestModel()
        elif algorithm == "rand":
            self.model = RandomModel()
        else:
            raise ValueError("algorithm should be cnn, rf or rand")

    def train(self):
        raise NotImplementedError

    def predict(self, image: np.ndarray) -> int:
        # image: 28x28x1
        if self.algorithm == "cnn":
            x = torch.tensor(image, dtype=torch.float32)
        elif self.algorithm == "rf":
            x = image.reshape(784)
        else:
            x = image[9:19, 9:19, 0]  # center crop 10x10

        return self.model.predict(x)


image = np.random.randint(0, 256, size=(28, 28, 1))

for algorithm in ["cnn", "rf", "rand"]:
    classifier = DigitClassifier(algorithm)
    print(algorithm, classifier.predict(image))
