import numpy as np
import keras
import matplotlib.pyplot as plt

# carregando o modelo salvo que foi treinado anteriormente
model = keras.models.load_model("cnn_mnist_model.keras")

# carregando apenas os dados de teste
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

# normalizando os valores dos pixels para o intervalo entre 0 e 1 (antes estavam entre 0 e 255)
x_test = x_test.astype("float32") / 255
# ajustando o formato das imagens para (28, 28, 1), só tem 1 canal de cor (escala de cinza)
x_test = np.expand_dims(x_test, -1)
# imprimindo o formato dos dados de teste para ver se ficou correto
print("x_test shape:", x_test.shape)
# imprimindo a quantidade de amostras de teste
print(x_test.shape[0], "test samples")

# escolhendo uma imagem de teste para ver se o modelo acerta
# i = 267
# escolhendo uma imagem aleatória
i = np.random.randint(0, x_test.shape[0])
print(f"Índice da imagem escolhida: {i}")
img = x_test[i]

# imprimindo o formato original da imagem escolhida
print("img shape:", img.shape)

# adicionando uma dimensão extra para representar o batch size (tamanho do lote)
# o modelo espera um lote de imagens, mesmo que seja apenas 1 imagem
# img_input = img[np.newaxis, ...]
img = np.expand_dims(img, 0)

# imprimindo o novo formato da imagem
print("novo img shape:", img.shape)

# prevendo a classe da imagem
pred = model.predict(img)
# ele escolhe a classe com maior probabilidade
pred_class = np.argmax(pred)
print(f"Rótulo verdadeiro: {y_test[i]}, Previsto: {pred_class}")

# esse comando img.squeeze() remove dimensões de tamanho 1, então a imagem volta a ter formato (28, 28)
# cmap="gray" diz para o matplotlib que a imagem é em escala de cinza
plt.imshow(img.squeeze(), cmap="gray")
# colocando o título da imagem com o rótulo previsto e o verdadeiro
plt.title(f"Previsto: {pred_class}, Verdadeiro: {y_test[i]}")
# axis serve para tirar os eixos x e y
plt.axis("off")
# mostrando a imagem
plt.show()
