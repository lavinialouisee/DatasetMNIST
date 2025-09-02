import numpy as np
import keras
from keras import layers

# número de classes (dígitos de 0 a 9)
num_classes = 10
# tamanho das imagens de entrada - 28x28 pixels, 1 canal de cor (escala de cinza)
input_shape = (28, 28, 1)

# carregando o dataset MNIST diretamente do Keras e dividindo os dados em treino e teste
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# normalizando os valores dos pixels para o intervalo entre 0 e 1 (antes estavam entre 0 e 255)
x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255
# acrescentando uma dimensão extra para representar o canal de cor - só tem 1 canal (escala de cinza)
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)
# imprimindo o formato dos dados de treino e teste para ver se ficou correto
print("x_train shape:", x_train.shape)
# imprimindo a quantidade de amostras de treino e teste
print(x_train.shape[0], "train samples")
print(x_test.shape[0], "test samples")

# convert class vectors to binary class matrices
# one-hot encoding - transformando os rótulos em vetores binários de 10 posições, uma para cada classe
# por exemplo, o rótulo 3 vira [0, 0, 0, 1, 0, 0, 0, 0, 0, 0] e a função de perda compara o vetor de probabilidades da rede com esse vetor one-hot
y_train = keras.utils.to_categorical(y_train, num_classes)
y_test = keras.utils.to_categorical(y_test, num_classes)

# construindo o modelo - uma CNN
# o sequencial quer dizer que as camadas são conectadas uma após a outra, a saída de uma é a entrada da próxima
model = keras.Sequential(
    [
        # camada de entrada, só para definir o formato dos dados
        keras.Input(shape=input_shape),
        # camada convolucional com 32 filtros, tamanho 3x3 e função de ativação ReLU, essa camada aplica filtros para extrair características das imagens
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        # camada de pooling com tamanho 2x2, essa camada reduz a dimensionalidade das imagens, max pooling pega o valor máximo de cada região, ajudando a manter as características mais importantes
        layers.MaxPooling2D(pool_size=(2, 2)),
        # segunda camada convolucional, agora com 64 filtros
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),  # segunda camada de pooling
        layers.Flatten(),  # essa camada transforma a matriz 2D das imagens em um vetor 1D, para poder conectar com as camadas densas
        # camada de dropout, que desliga 50% dos neurônios aleatoriamente durante o treino, ajudando a evitar overfitting
        layers.Dropout(0.5),
        # camada densa (totalmente conectada) com 10 neurônios (uma para cada classe) e função de ativação softmax, que transforma os valores em probabilidades
        layers.Dense(num_classes, activation="softmax"),
    ]
)

# mostrando um resumo do modelo construído com as entradas, saídas e quantidade de parâmetros treináveis em cada camada
model.summary()

# treinando o modelo
# definindo o tamanho do batch - quantas imagens são processadas antes de atualizar os pesos do modelo
batch_size = 128
# definindo o número de épocas - quantas vezes o modelo vai ver todo o conjunto de dados de treino
epochs = 15

# compilando o modelo, definindo a função de perda, o otimizador e a métrica de avaliação
# categorical_crossentropy é a função de perda usada para problemas de classificação multiclasse com one-hot encoding
# adam é um otimizador eficiente que ajusta os pesos do modelo para minimizar a função de perda
# accuracy é a métrica que mede a porcentagem de previsões corretas
model.compile(loss="categorical_crossentropy",
              optimizer="adam", metrics=["accuracy"])

# treinando o modelo com os dados de treino, tamanho do batch, número de épocas e 10% dos dados de treino usados para validação
model.fit(x_train, y_train, batch_size=batch_size,
          epochs=epochs, validation_split=0.1)

# avaliando o modelo com os dados de teste
score = model.evaluate(x_test, y_test, verbose=0)
# imprimindo a perda e a acurácia nos dados de teste
print("Test loss:", score[0])
print("Test accuracy:", score[1])

# salvando o modelo treinado
model.save("cnn_mnist_model.keras")
