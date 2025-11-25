import json
from src.config import PARENT_ROOT
import seaborn as sns
import matplotlib.pyplot as plt
with open(PARENT_ROOT+"results/iter_190_action_visits.json", "r") as read_file:
    print("Converting JSON encoded data into Python dictionary")
    developer = json.load(read_file)
    for ep_ind,eps in enumerate(developer):
        for step_ind, step in enumerate(eps):
            keys = [float(i) for i in step.keys()]
            # get values in the same order as keys, and parse percentage values
            vals = [float(i) for i in step.values()]
            sns.barplot(x=keys, y=vals,)
            plt.savefig(PARENT_ROOT+f'results/ep_{ep_ind}_step_{step_ind}.jpg')
            # plt.show()

            # for action,count in step.items():
            # sns.displot(step,count, x="action", hue="count", kind="kde", fill=True)

            a =1

penguins = sns.load_dataset("penguins")
sns.displot(penguins, x="flipper_length_mm")