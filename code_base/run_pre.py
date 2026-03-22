import os

def run_exp(pre_lr=0.03, gamma=0.2, step_size=10):
    pre_max_epoch = 20
    shot = 1
    train_query = 15
    way = 5
    gpu = 0
    base_lr = 0.01

    the_command = 'python main.py' \
                  + ' --pre_max_epoch=' + str(pre_max_epoch) \
                  + ' --shot=' + str(shot) \
                  + ' --train_query=' + str(train_query) \
                  + ' --way=' + str(way) \
                  + ' --pre_step_size=' + str(step_size) \
                  + ' --pre_gamma=' + str(gamma) \
                  + ' --gpu=' + str(gpu) \
                  + ' --base_lr=' + str(base_lr) \
                  + ' --pre_lr=' + str(pre_lr) \
                  + ' --phase=pre_train'

    os.system(the_command)


run_exp(pre_lr=0.03, gamma=0.2, step_size=10)