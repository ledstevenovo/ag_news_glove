import re
import numpy as np
import torch
import torch.nn as nn

from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report


def tokenize(text):
    text = text.lower()
    return re.findall(r"[a-z]+", text)


def build_vocab(texts, max_vocab_size=30000):
    word_count = {}

    for text in texts:
        for word in tokenize(text):
            word_count[word] = word_count.get(word, 0) + 1

    sorted_words = sorted(
        word_count.items(),
        key=lambda x: x[1],
        reverse=True
    )

    vocab = {"<pad>": 0, "<unk>": 1}

    for word, _ in sorted_words[:max_vocab_size - 2]:
        vocab[word] = len(vocab)

    return vocab


def load_glove_for_vocab(glove_path, vocab, dim=50):
    embedding_matrix = np.random.normal(
        scale=0.6,
        size=(len(vocab), dim)
    ).astype("float32")

    embedding_matrix[vocab["<pad>"]] = np.zeros(dim)

    found = 0
    skipped = 0

    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            values = line.strip().split()

            if len(values) != dim + 1:
                skipped += 1
                continue

            word = values[0]

            if word in vocab:
                try:
                    vector = np.asarray(values[1:], dtype="float32")
                    embedding_matrix[vocab[word]] = vector
                    found += 1
                except ValueError:
                    skipped += 1

    print("Found embeddings:", found)
    print("Skipped invalid lines:", skipped)

    return embedding_matrix


def encode_text(text, vocab, max_len=80):
    words = tokenize(text)
    ids = []

    for word in words[:max_len]:
        ids.append(vocab.get(word, vocab["<unk>"]))

    while len(ids) < max_len:
        ids.append(vocab["<pad>"])

    return ids


class AGNewsDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=80):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        input_ids = encode_text(
            self.texts[idx],
            self.vocab,
            self.max_len
        )

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )


class BiLSTMAttentionClassifier(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=128, num_classes=4):
        super().__init__()

        vocab_size, embed_dim = embedding_matrix.shape

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.embedding.weight.data.copy_(
            torch.tensor(embedding_matrix)
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids):
        embeds = self.embedding(input_ids)

        outputs, _ = self.lstm(embeds)

        scores = self.attention(outputs).squeeze(-1)
        weights = torch.softmax(scores, dim=1)

        context = torch.sum(outputs * weights.unsqueeze(-1), dim=1)

        logits = self.classifier(context)

        return logits


dataset = load_dataset("ag_news")

train_data = dataset["train"].select(range(20000))
test_data = dataset["test"]

train_texts = train_data["text"]
train_labels = train_data["label"]

test_texts = test_data["text"]
test_labels = test_data["label"]

vocab = build_vocab(train_texts, max_vocab_size=30000)

glove_path = "wiki_giga_2024_50_MFT20_vectors_seed_123_alpha_0.75_eta_0.075_combined.txt"
embedding_matrix = load_glove_for_vocab(glove_path, vocab, dim=50)

train_dataset = AGNewsDataset(train_texts, train_labels, vocab)
test_dataset = AGNewsDataset(test_texts, test_labels, vocab)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

model = BiLSTMAttentionClassifier(
    embedding_matrix=embedding_matrix,
    hidden_dim=128,
    num_classes=4
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 3

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for input_ids, labels in train_loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(input_ids)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print("Epoch:", epoch + 1, "Loss:", total_loss / len(train_loader))


model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for input_ids, labels in test_loader:
        input_ids = input_ids.to(device)

        logits = model(input_ids)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

acc = accuracy_score(all_labels, all_preds)

print("Test Accuracy:", acc)

print(classification_report(
    all_labels,
    all_preds,
    target_names=["World", "Sports", "Business", "Sci/Tech"]
))