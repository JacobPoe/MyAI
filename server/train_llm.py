import sys
from utils.nlp.trainer import Trainer

model_id = sys.argv[1]
resume_from_checkpoint = sys.argv[2]

trainer = Trainer(model_id, resume_from_checkpoint.lower() == "true")
trainer.init_training_helpers()

trainer.start()
