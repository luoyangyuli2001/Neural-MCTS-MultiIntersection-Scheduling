from RTSNNet import RTSNNet,RTSNNet_,PNet,VNet
import torch
import torch.nn as nn
import torch.onnx
# Your RTSNNet class definition should be here

# Create a model instance
board_size = (4, 8, 3)  # Example board size
action_size = 64  # Example action size

# model = RTSNNet_(board_size, action_size)
# model.eval()
# x = torch.randn(1, board_size[2], board_size[0], board_size[1])
# x_in_valid  = torch.zeros([1, action_size])
# torch.onnx.export(model, (x,x_in_valid), "model_.onnx")

# model = RTSNNet(board_size, action_size)
# model.eval()
# x = torch.randn(1, board_size[0], board_size[1], board_size[2])
# x_in_valid  = torch.zeros([1, action_size])
# torch.onnx.export(model, (x,x_in_valid), "model.onnx")

p_model = PNet(board_size, action_size)
p_model.eval()
v_model = VNet(board_size, action_size)
v_model.eval()
x = torch.randn(1, board_size[0], board_size[1], board_size[2])
x_in_valid  = torch.zeros([1, action_size])
torch.onnx.export(p_model, (x,x_in_valid), "p_model.onnx")
torch.onnx.export(v_model, (x,x_in_valid), "v_model.onnx")
print('done')
