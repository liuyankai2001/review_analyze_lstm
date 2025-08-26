import torch
from model import ReviewAnalyzeModel
import config
from tokenizer import JiebaTokenizer
from dataset import get_dataloader
from predict import predict_batch

def evaluate(dataloader, model, device):
    total_count = 0
    correct_count = 0
    for inputs,targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.tolist()
        outputs = predict_batch(inputs,model)
        for output,target in zip(outputs,targets):
            output = 1 if output>0.5 else 0
            total_count+=1
            if output==target:
                correct_count+=1
    return correct_count / total_count


def run_evaluate():
    # 加载资源
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = JiebaTokenizer.from_vocab(config.PROCESS_DATA_DIR / 'vocab.txt')
    model = ReviewAnalyzeModel(tokenizer.vocab_size,tokenizer.pad_token_id).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt'))
    dataloader = get_dataloader(False)
    acc = evaluate(dataloader,model,device)
    print("======== 评估结果 ========")
    print(f"acc:{acc}")

if __name__ == '__main__':
    run_evaluate()