import torch

import config
from model import ReviewAnalyzeModel
from tokenizer import JiebaTokenizer

def predict_batch(input_tensor,model):
    """
    批量预测
    :param input_tensor:输入张量 [batch_size, seq_len]
    :param model:模型
    :return:一批预测结果 [batch_size]
    """
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)
        return torch.sigmoid(outputs).tolist()



def predict(user_input, model, tokenizer, device):
    index_list = tokenizer.encode(user_input,config.SEQ_LEN)
    input_tensor = torch.tensor([index_list]).to(device)
    batch_result = predict_batch(input_tensor,model)
    return batch_result[0]



def run_predict():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = JiebaTokenizer.from_vocab(config.PROCESS_DATA_DIR / 'vocab.txt')
    model = ReviewAnalyzeModel(tokenizer.vocab_size, tokenizer.pad_token_id).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt'))
    print("请输入评价：（q或者quit退出）")
    while True:
        user_input = input("> ")
        if user_input in ['q','quit']:
            print("程序已退出！")
            break
        if user_input.strip()=='':
            print('请输入评价')
            continue
        result = predict(user_input,model,tokenizer,device)
        if result>0.5:
            print(f"好评（置信度：{result}）")
        else:

            print(f'差评：（置信度：{1-result}）')

if __name__ == '__main__':
    run_predict()