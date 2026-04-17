import os
import tqdm
import json
import cv2
import torch.nn.functional as F
import numpy as np
import torch
from lib.helpers.save_helper import load_checkpoint
from lib.helpers.decode_helper import extract_dets_from_outputs
from lib.helpers.decode_helper import decode_detections
from lib.helpers.utils_helper import calc_iou
import time
import numpy as np
from utils import misc

activation = {}  # 保存获取的输出########################################################
def get_activation(name):########################################################
    def hook(model, input, output):
        activation[name] = output[0].detach()##att for our
        # activation[name] = output.detach()
        # print(222222222222222222222222222222222,output[0].shape)
        # print(111111111111111111111111111,output[1].shape)
    return hook


def merge_image(heatmap, image_path):
    img = cv2.imread(image_path)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    # grad_cam_img = heatmap
    grad_cam_img = heatmap + img*0.5
    grad_cam_img = (grad_cam_img / grad_cam_img.max())*255
    # # 可视化图像
    # b, g, r = cv2.split(grad_cam_img)
    # grad_cam_img = cv2.merge([r,g,b])*255
    # cv2.imshow("cv2Merge", grad_cam_img)
    # print(11111111111,grad_cam_img)


    cv2.imwrite('attention_50.jpg', grad_cam_img)
class Tester(object):
    def __init__(self, cfg, model, dataloader, logger,loss, train_cfg=None, model_name='mono3dvg'):
        self.cfg = cfg
        self.model = model
        self.dataloader = dataloader
        self.max_objs = dataloader.dataset.max_objs    # max objects per images, defined in dataset
        self.class_name = dataloader.dataset.class_name
        self.output_dir = os.path.join('./' + train_cfg['save_path'], model_name)
        self.dataset_type = cfg.get('type', 'Mono3DRefer')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = logger
        self.model_name = model_name
        self.mono3dvg_loss = loss
        #self.all_data=[]
    def test(self,test_dir):
        # test a checkpoint
        checkpoint_path = os.path.join(self.output_dir, self.cfg['pretrain_model'])
        assert os.path.exists(checkpoint_path)
        load_checkpoint(model=self.model,
                        optimizer=None,
                        filename=checkpoint_path,
                        map_location=self.device,
                        logger=self.logger)
        self.model.to(self.device)
        self.inference(test_dir)

    def inference(self,test_dir):
        torch.set_grad_enabled(False)
        self.model.eval()
        # print(self.model)
        # with open("/Mono3DRefer/test_instanceID_split.json", "r") as file:
        with open(test_dir, "r") as file:
            test_instanceID_spilt = json.load(file)
        results = {}
        iou_3dbox_test = {"Unique": [], "Multiple": [], "Overall": [], "Near": [], "Medium": [], "Far": [],
                          "Easy": [], "Moderate": [], "Hard": []}

        # draw_test={'ins_id':[],'caption_id':[],'pred_3D':[]}
        # ins_id=[]
        # caotion_id=[]
        progress_bar = tqdm.tqdm(total=len(self.dataloader), leave=True, desc='Evaluation Progress')
        model_infer_time = 0
        for batch_idx, (inputs, calibs, targets, info) in enumerate(self.dataloader):
            # load evaluation data and move data to GPU.
            inputs = inputs.to(self.device)
            calibs = calibs.to(self.device)
            img_sizes = info['img_size'].to(self.device)
            gt_3dboxes = info['gt_3dbox']
            gt_3dboxes = [[float(gt_3dboxes[j][i].detach().cpu().numpy()) for j in range(len(gt_3dboxes)) ] for i in range(len(gt_3dboxes[0]))]

            captions = targets["text"]
            captions_d=targets["text_d"]
            im_name = targets['image_id']
            instanceID = targets['instance_id']
            ann_id = targets['anno_id']
            batch_size = inputs.shape[0]
            start_time = time.time()
            # self.model.depth_predictor.depth_encoder.layers[0].register_forward_hook(get_activation('norm1'))########################################################
            # outputs = self.model(inputs, calibs,  img_sizes, captions, im_name, instanceID, ann_id)
            # attn = torch.mean(F.relu(activation['norm1']).permute(1, 2, 0).reshape(1,256,24,80),dim=1).squeeze(0).cpu().numpy()########################################################
            # # attn,inds = torch.max(activation['cross_attn'].permute(1, 2, 0).reshape(1,256,24,80),dim=1)########################################################
            # # attn=attn.squeeze(0).cpu().numpy()
            # print(22222222222222,attn)
            # merge_image(attn,'./000008.png')

            # self.model.depth_predictor.register_forward_hook(get_activation('norm3'))  ########################################################
            outputs = self.model(inputs, calibs, img_sizes, captions, im_name, instanceID, ann_id)
            #self.all_data.append(gather_data)

            # print(33333333333333333333333,activation['cross_attn'].shape)
            # activation['out_proj']=activation['cross_attn'].permute(1,2,0).reshape(-1,256,24,80)
            # attn = torch.mean(F.relu(activation['norm3']),dim=1).squeeze(0).cpu().numpy()########################################################
            # # # attn, inds = torch.max(activation['norm3'],dim=1) ########################################################
            # # # attn = attn.squeeze(0).cpu().numpy()
            # print(22222222222222, attn.shape)
            # merge_image(attn, './000050.png')

            end_time = time.time()
            model_infer_time += end_time - start_time

            dets = extract_dets_from_outputs(outputs=outputs, K=self.max_objs, topk=self.cfg['topk'])

            dets = dets.detach().cpu().numpy()

            # get corresponding calibs & transform tensor to numpy
            calibs = [self.dataloader.dataset.get_calib(index) for index in info['img_id']]
            info = {key: val.detach().cpu().numpy() for key, val in info.items() if key not in ['gt_3dbox']}
            cls_mean_size = self.dataloader.dataset.cls_mean_size
            dets, pred_3dboxes,pred_ = decode_detections(
                dets=dets,
                info=info,
                calibs=calibs,
                cls_mean_size=cls_mean_size,)

            for i in range(batch_size):
                instanceID = info['instance_id'][i]
                # if instanceID==24636:
                #     import matplotlib.pyplot as plt
                #     output_data=torch.mean(outputs['pred_depth_map_logits'][i],dim=0).cpu()
                #
                #     output_data = output_data.detach().numpy()
                #     # 创建一个图形
                #     plt.figure(figsize=(10, 5))
                #     # 遍历每个输出并绘制
                #     for i in range(output_data.shape[0]):
                #         plt.imshow(output_data,cmap='gray')  # 假设通道数为 3，如果是灰度图可以使用 cmap='gray'
                #         plt.axis('off')
                #     # 保存图形为图片
                #     plt.savefig('output_visualization.png', bbox_inches='tight', pad_inches=0)
                #     plt.close()  # 关闭图形以释放内存
                pre_box3D = np.array(pred_3dboxes[i])
                pre_box3D = np.array([pre_box3D[3], pre_box3D[4], pre_box3D[5], pre_box3D[0],pre_box3D[1], pre_box3D[2]], dtype=np.float32)
                gt_box3D = np.array(gt_3dboxes[i])
                gt_box3D = np.array([gt_box3D[3], gt_box3D[4], gt_box3D[5], gt_box3D[0], gt_box3D[1], gt_box3D[2]],dtype=np.float32)

                gt_box3D[1] -= gt_box3D[3] / 2    # real 3D center in 3D space
                pre_box3D[1] -= pre_box3D[3] / 2  # real 3D center in 3D space
                IoU = calc_iou(pre_box3D, gt_box3D)
                # if IoU > 0.85: #draw_test={'ins_id':[],'caption_id':[]}
                #     draw_test['ins_id'].append(int(instanceID))
                #     draw_test['caption_id'].append(str(captions[i]))
                #     draw_test['pred_3D'].append(np.array(pred_3dboxes[i]).tolist())
                iou_3dbox_test["Overall"].append(IoU)
                if instanceID in test_instanceID_spilt['Unique']:
                    iou_3dbox_test["Unique"].append(IoU)
                else:
                    iou_3dbox_test["Multiple"].append(IoU)

                if instanceID in test_instanceID_spilt['Near']:
                    iou_3dbox_test["Near"].append(IoU)
                elif instanceID in test_instanceID_spilt['Medium']:
                    iou_3dbox_test["Medium"].append(IoU)
                elif instanceID in test_instanceID_spilt['Far']:
                    iou_3dbox_test["Far"].append(IoU)

                if instanceID in test_instanceID_spilt['Easy']:
                    iou_3dbox_test["Easy"].append(IoU)
                elif instanceID in test_instanceID_spilt['Moderate']:
                    iou_3dbox_test["Moderate"].append(IoU)
                elif instanceID in test_instanceID_spilt['Hard']:
                    iou_3dbox_test["Hard"].append(IoU)
            results.update(dets)
            progress_bar.update()

            if batch_idx % 30 == 0:
                acc5 = np.sum(np.array((np.array(iou_3dbox_test["Overall"]) > 0.5), dtype=float)) / len(iou_3dbox_test["Overall"])
                acc25 = np.sum(np.array((np.array(iou_3dbox_test["Overall"]) > 0.25), dtype=float)) / len(iou_3dbox_test["Overall"])
                miou = sum(iou_3dbox_test["Overall"]) / len(iou_3dbox_test["Overall"])

                print_str ='Epoch: [{}/{}]\t' \
                           'Accu25 {acc25:.2f}%\t' \
                           'Accu5 {acc5:.2f}%\t' \
                           'Mean_iou {miou:.2f}%\t' \
                    .format(
                    batch_idx, len(self.dataloader), \
                    acc25=acc25 * 100, acc5=acc5 * 100, miou=miou * 100
                )
                # print(print_str)
                self.logger.info(print_str)
#####################################
        # print('distance:',distance/(batch_idx+1))
        # print('cos_sim:',cos_sim/(batch_idx+1))
        # all_data = np.stack(self.all_data, axis=0)
        #all_data=np.concatenate(self.all_data, axis=0)
        # print(11111111111111111111,np.vstack(gather_data).shape)
        # with open("all_epochs.txt", "a") as f:  # 'a'表示追加模式
        #     np.savetxt(f, np.vstack(gather_data), fmt="%.4f")
        print("inference on {} objects, inference time {} ".format(len(self.dataloader), model_infer_time/len(self.dataloader)))
        progress_bar.close()

        # save the result for evaluation.
        self.logger.info('==> Mono3DVG Evaluation ...')

        for split_name, iou_3dbox in iou_3dbox_test.items():
            print("------------" + split_name + "------------")
            acc5 = np.sum(np.array((np.array(iou_3dbox) > 0.5), dtype=float)) / len(iou_3dbox)
            acc25 = np.sum(np.array((np.array(iou_3dbox) > 0.25), dtype=float)) / len(iou_3dbox)
            miou = sum(iou_3dbox) / len(iou_3dbox)
            print_str = 'Accu25 {acc25:.2f}%\t' \
                        'Accu5 {acc5:.2f}%\t' \
                        'Mean_iou {miou:.2f}%\t' \
                .format(
                acc25=acc25 * 100, acc5=acc5 * 100, miou=miou * 100
            )
            print(print_str)

        # with open( "test_results.json",'w') as f:
        #     json.dump(draw_test, f, indent=4)


    def evaluate(self, epoch,eval_dir):
        torch.set_grad_enabled(False)
        self.model.eval()
        eval_list=[]
        iou_3dbox = []
        for batch_idx, (inputs, calibs, targets, info) in enumerate(self.dataloader):
            # load evaluation data and move data to GPU.
            inputs = inputs.to(self.device)
            calibs = calibs.to(self.device)
            img_sizes = info['img_size'].to(self.device)
            gt_3dboxes = info['gt_3dbox']
            gt_3dboxes = [[float(gt_3dboxes[j][i].detach().cpu().numpy()) for j in range(len(gt_3dboxes)) ] for i in range(len(gt_3dboxes[0]))]
            # print(111111111111,info.keys())
            # print(222222222222,targets)
            captions = targets["text"]
            captions_d=targets['text_d']
            im_name = targets['image_id']
            instanceID = targets['instance_id']
            ann_id = targets['anno_id']
            batch_size = inputs.shape[0]

            for key in targets.keys():
                if key not in ['image_id', 'text','text_d']:
                    targets[key] = targets[key].to(self.device)
            targets = self.prepare_targets(targets, batch_size)
###########################################################
            outputs = self.model(inputs, calibs,  img_sizes, captions, im_name, instanceID, ann_id)

            # compute Loss
            mono3dvg_losses_dict = self.mono3dvg_loss(outputs, targets)
            weight_dict = self.mono3dvg_loss.weight_dict
            mono3dvg_losses_dict = misc.reduce_dict(mono3dvg_losses_dict)
            mono3dvg_losses_dict_log = {}
            mono3dvg_losses_log = 0
            for k in mono3dvg_losses_dict.keys():
                if k in weight_dict:
                    mono3dvg_losses_dict_log[k] = (mono3dvg_losses_dict[k] * weight_dict[k]).item()
                    mono3dvg_losses_log += mono3dvg_losses_dict_log[k]
            mono3dvg_losses_dict_log["loss_mono3dvg"] = mono3dvg_losses_log

            dets = extract_dets_from_outputs(outputs=outputs, K=self.max_objs, topk=self.cfg['topk'])
            dets = dets.detach().cpu().numpy()
            # get corresponding calibs & transform tensor to numpy
            calibs = [self.dataloader.dataset.get_calib(index) for index in info['img_id']]
            info = {key: val.detach().cpu().numpy() for key, val in info.items() if key not in ['gt_3dbox']}
            cls_mean_size = self.dataloader.dataset.cls_mean_size

            dets, pred_3dboxes,preds_ = decode_detections(
                dets=dets,
                info=info,
                calibs=calibs,
                cls_mean_size=cls_mean_size,)
            # print(22222222222,dets.keys())
            class_key = list(dets.keys())
            for i in range(batch_size):
                class_num=dets[class_key[i]]
                pre_box3D = np.array(pred_3dboxes[i])
                pre_box3D = np.array([pre_box3D[3], pre_box3D[4], pre_box3D[5], pre_box3D[0], pre_box3D[1], pre_box3D[2]],dtype=np.float32)
                gt_box3D = np.array(gt_3dboxes[i])
                gt_box3D = np.array([gt_box3D[3], gt_box3D[4], gt_box3D[5], gt_box3D[0], gt_box3D[1], gt_box3D[2]],dtype=np.float32)

                gt_box3D[1] -= gt_box3D[3] / 2    # real 3D center in 3D space
                pre_box3D[1] -= pre_box3D[3] / 2  # real 3D center in 3D space
                IoU = calc_iou(pre_box3D, gt_box3D)
                iou_3dbox.append(IoU)
                pred_out={'class_pred':class_num,'img_id':int(info['img_id'][i]),'instance_id':int(info['instance_id'][i]),'pred_3D':preds_[i],
                          'occlusion':info['occlusion'][i],'trucation':info['trucation'][i]}
                eval_list.append(pred_out)
            if batch_idx % 30 == 0:
                acc5 = np.sum(np.array((np.array(iou_3dbox) > 0.5), dtype=float)) / len(iou_3dbox)
                acc25 = np.sum(np.array((np.array(iou_3dbox) > 0.25), dtype=float)) / len(iou_3dbox)
                miou = sum(iou_3dbox) / len(iou_3dbox)

                print_str ='Evaluation: [{}][{}/{}]\t' \
                           'Loss_mono3dvg: {:.2f}\t' \
                           'Accu25 {:.2f}%\t' \
                           'Accu5 {:.2f}%\t' \
                           'Mean_iou {:.2f}%\t' \
                    .format(
                    epoch, batch_idx, len(self.dataloader), \
                    mono3dvg_losses_dict_log["loss_mono3dvg"], \
                    acc25 * 100, acc5 * 100,\
                    miou * 100
                )
                # print(print_str)
                self.logger.info(print_str)
        import json
        from datetime import datetime
        current_time = datetime.now().strftime('%Y%m%d_%H%M%S')

        # 设置JSON文件路径，文件名以实时时间命名
        file_name=f'eval_{current_time}.json'
        json_file_path = os.path.join(eval_dir, file_name)
        json_str=json.dumps(eval_list)
        with open(json_file_path, 'w') as file:
            file.write(json_str)
        acc5 = np.sum(np.array((np.array(iou_3dbox) > 0.5), dtype=float)) / len(iou_3dbox)
        acc25 = np.sum(np.array((np.array(iou_3dbox) > 0.25), dtype=float)) / len(iou_3dbox)
        miou = sum(iou_3dbox) / len(iou_3dbox)
        print_str = 'Loss_mono3dvg: {:.2f}\t' \
                    'Accu25 {:.2f}%\t' \
                    'Accu5 {:.2f}%\t' \
                    'Mean_iou {:.2f}%\t' \
            .format(
            mono3dvg_losses_dict_log["loss_mono3dvg"],
            acc25 * 100, acc5 * 100,
            miou * 100
        )
        # print("Final Evaluation Result: ",print_str)
        self.logger.info("Final Evaluation Result: "+ print_str)
        return acc25* 100, acc5* 100, mono3dvg_losses_dict_log["loss_mono3dvg"]

    def prepare_targets(self, targets, batch_size):
        targets_list = []
        mask = targets['mask_2d']

        key_list = ['labels', 'boxes', 'calibs', 'depth', 'size_3d', 'heading_bin', 'heading_res', 'boxes_3d']
        for bz in range(batch_size):
            target_dict = {}
            for key, val in targets.items():
                if key in key_list:
                    target_dict[key] = val[bz][mask[bz]]
            targets_list.append(target_dict)
        return targets_list



