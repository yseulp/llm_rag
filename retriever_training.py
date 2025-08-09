from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

train_examples = [
    InputExample(texts=["Was ist Ghost?", "Ghost ist ein ..."]),
    InputExample(texts=["Was bedeutet Just-in-Time?", "Just-in-Time ist eine Methode..."]),
]
 
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# train setting 
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
train_loss = losses.MultipleNegativesRankingLoss(model) 

# train
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=1,
    output_path="fine-tuned-embedder"
)