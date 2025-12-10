
#%% Imports
import umbridge
import numpy as np
from matplotlib import pyplot as plt

#%% Create umbridge HTTPModel
model = umbridge.HTTPModel("http://0.0.0.0:4242", "PDEModel")

#%% Evaluate model
input = [[20]*model.get_input_sizes()[0]]
output = np.array(model(input)[0])

#%% Plot output
plt.plot(output.reshape( 5,7).T)

