import torch as tc
import torch.nn as nn

# INR Decoder

# We use eight fully connected layers with less nodes per layer with tanh activations
# The decoder has 256 neurons for each later and the latent space has 32 dimensions
class INR(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim + 3, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.fc4 = nn.Linear(256, 256)
        self.fc5 = nn.Linear(256, 256)
        self.fc6 = nn.Linear(256, 256)
        self.fc7 = nn.Linear(256, 256)
        self.fc8 = nn.Linear(256, 1)

        self.tanh = nn.Tanh()

    def forward(self, q, x):
        """Forward pass of the INR decoder, which joins one SDF value 
        for each pair of latent code q and query coordinate x
        
        Input:
            q (tc.Tensor): Latent geometry vector of shape (batch_size, latent_dim)
            x (tc.Tensor): Query coordinates of shape (batch_size, 3)
        Output:
            tc.Tensor: Predicted SDF values of shape (batch_size,)
        """
        h = tc.cat([q, x], dim=-1)
        h = self.tanh(self.fc1(h))
        h = self.tanh(self.fc2(h))
        h = self.tanh(self.fc3(h))
        h = self.tanh(self.fc4(h))
        h = self.tanh(self.fc5(h))
        h = self.tanh(self.fc6(h))
        h = self.tanh(self.fc7(h))
        return self.fc8(h).squeeze(-1)

    # our goal with the INR loss is we have this decoder architecture
    # given a decoder D, we want to obtain the signed distance approximation D(q, x)
    # at a query coordinate x in R^3 
    # encoded with the latent geometry vector q in R^d
    def loss_SDF(self, pred, target, w_geometry = 1.0):
        """Compute the SDF loss between the predicted and ground truth SDF values
        
        Input:
            pred (tc.Tensor): Predicted SDF values of shape (batch_size,)
            target (tc.Tensor): Ground truth SDF values of shape (batch_size,)
            w_geometry (float): Weight for the geometry loss
        Output:
            tc.Tensor: Computed SDF loss
        """
        # the MSE is formed between decoder outputs and groundtrth SDF(x) samples 
        # the SDF samples are obtained from the SDFDataset
        # the INR is trained to minimize the difference between the predicted SDF and the ground truth SDF
        return ((w_geometry * (pred - target)** 2) ).mean()
