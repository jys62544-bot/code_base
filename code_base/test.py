import os


def run_exp(num_batch=1000, shot=1, train_query=15, lr1=0.00006, lr2=0.0006, base_lr=0.006, update_step=15, gamma=0.3):
    max_epoch = 35
    way = 5
    step_size = 10
    gpu = 0

    the_command = 'python main.py' \
                  + ' --max_epoch=' + str(max_epoch) \
                  + ' --num_batch=' + str(num_batch) \
                  + ' --shot=' + str(shot) \
                  + ' --train_query=' + str(train_query) \
                  + ' --way=' + str(way) \
                  + ' --meta_lr1=' + str(lr1) \
                  + ' --meta_lr2=' + str(lr2) \
                  + ' --step_size=' + str(step_size) \
                  + ' --gamma=' + str(gamma) \
                  + ' --gpu=' + str(gpu) \
                  + ' --base_lr=' + str(base_lr) \
                  + ' --update_step=' + str(update_step)

    os.system(the_command + ' --phase=meta_eval')


run_exp(num_batch=600, shot=1, train_query=15,lr1=0.0001, lr2=0.001, base_lr=0.01, update_step=100, gamma=0.1)
