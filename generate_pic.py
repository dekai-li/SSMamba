import numpy as np
import sklearn

import matplotlib.pyplot as plt

indianpines_colors = np.array([[0, 0, 0],
                       [255, 0, 0],
                       [0, 255, 0],
                       [0, 0, 255],
                       [255, 255, 0],
                       [255, 0, 255],
                       [0, 255, 255],
                       [200, 100, 0],
                       [0, 200, 100],
                       [100, 0, 200],
                       [200, 0, 100],
                       [100, 200, 0],
                       [0, 100, 200],
                       [150, 75, 75],
                       [75, 150, 75],
                       [75, 75, 150],
                       [255, 100, 100],
                       [100, 255, 100],
                       [100, 100, 255],
                       [255, 150, 75],
                       [75, 255, 150],
                       [150, 75, 255],
                       [50, 50, 50],
                       [100, 100, 100],
                       [150, 150, 150],
                       [200, 200, 200],
                       [250, 250, 250],
                       [100, 0, 0],
                       [200, 0, 0],
                       [0, 100, 0],
                       [0, 200, 0],
                       [0, 0, 100],
                       [0, 0, 200],
                       [100, 100, 0],
                       [200, 200, 0],
                       [100, 0, 100],
                       [200, 0, 200],
                       [0, 100, 100],
                       [0, 200, 200]])
indianpines_colors = sklearn.preprocessing.minmax_scale(indianpines_colors, feature_range=(0, 1))

def classification_map(img, ground_truth, dpi, save_path):
    fig = plt.figure(frameon=False)
    fig.set_size_inches(ground_truth.shape[1] * 2.0 / dpi, ground_truth.shape[0] * 2.0 / dpi)

    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    fig.add_axes(ax)

    ax.imshow(img)
    fig.savefig(save_path, dpi=dpi)
    
    return 0 


def generate(image, gt, index, nTrain_perClass, nvalid_perClass, test_pred, OA, halfsize, dataset, day_str, num, model_name):  
    number_of_rows = np.size(image,0)
    number_of_columns = np.size(image,1)
     
    gt_thematic_map = np.zeros(shape=(number_of_rows, number_of_columns, 3))
    predicted_thematic_map = np.zeros(shape=(number_of_rows, number_of_columns, 3))
    for i in range(number_of_rows):
        for j in range(number_of_columns):
            gt_thematic_map[i, j, :] = indianpines_colors[gt[i,j]]
            predicted_thematic_map[i, j, :] = indianpines_colors[gt[i,j]]
    nclass = np.max(gt)
    
    fl = 0
    for i in range(nclass):
        # print('test lable of class:',i)
        matrix = index[i]
        temprow = matrix[:,0]
        tempcol = matrix[:,1]
        m = len(temprow)
        fl = fl - nTrain_perClass[i] - nvalid_perClass[i]
        for j in range(nTrain_perClass[i] + nvalid_perClass[i], m):
            predicted_thematic_map[temprow[j], tempcol[j], :] = indianpines_colors[test_pred[fl + j]+1]
        fl = fl + m
        
 
    predicted_thematic_map = predicted_thematic_map[halfsize:number_of_rows -halfsize,halfsize:number_of_columns-halfsize,: ]
    gt_thematic_map = gt_thematic_map[halfsize:number_of_rows -halfsize,halfsize:number_of_columns-halfsize,: ]     
    classification_map(predicted_thematic_map, gt, 600,
                       './11/' + dataset + '_' + str(num) +  '.png')
    
    return predicted_thematic_map, gt_thematic_map