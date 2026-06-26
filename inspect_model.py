import pickle

with open("models/face_model.pkl", "rb") as f:
    model = pickle.load(f)

print(type(model))
print(model)