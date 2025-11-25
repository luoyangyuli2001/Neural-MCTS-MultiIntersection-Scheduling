from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

logdir = "./runs/eval/" + datetime.now().strftime("%Y%m%d-%H%M%S")
global_writer = SummaryWriter(logdir)