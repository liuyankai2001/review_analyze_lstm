from torch import nn
import config


class ReviewAnalyzeModel(nn.Module):

    def __init__(self,vocab_size,padding_index):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=vocab_size,embedding_dim=config.EMBEDDING_DIM,padding_idx=padding_index)
        self.lstm = nn.LSTM(input_size=config.EMBEDDING_DIM,hidden_size=config.HIDDEN_SIZE,batch_first=True)
        self.linear = nn.Linear(in_features=config.HIDDEN_SIZE,out_features=1)

    def forward(self,x):
        # x.shape [batch_size, seq_len]
        embed = self.embedding(x) # [batch_size, seq_len, embedding_dim]
        output,_ = self.lstm(embed) # [batch_size, seq_len, hidden_size]
        last_hidden = output[:,-1,:]
        res = self.linear(last_hidden).squeeze(dim=1)
        return res #[batch_size, 1]