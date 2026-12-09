"""Conservative Gemma evaluation batching with a per-task serial parity gate."""
from pathlib import Path
import time

from PIL import Image
import torch

from primary_ml_cka.baselines.protocol import atomic
from primary_ml_cka.prompts.chat_templates import classification_messages, render_chat_template


def generated_length(tokens, eos_ids, pad_id):
    for index, token in enumerate(tokens):
        if token in eos_ids:
            return index + 1
        if token == pad_id:
            return index
    return len(tokens)


class GemmaBatchEval:
    def __init__(self, model, processor, image_generator, generate, audit_path):
        self.model = model
        self.processor = processor
        self.image_generator = image_generator
        self.generate = generate
        self.audit_path = audit_path
        self.audit = {}
        self.pending_answers = {}
        self.sizes = {"imagenet": 4, "crossvlad": 2, "llava": 2}

    def _single(self, item):
        _, _, task, _, row, _, image, query, _ = item
        if task == "imagenet":
            response = self.image_generator.generate_label(Path(image), query["text"])
            return {"text": response.raw_output, "label": response.parsed_label,
                    "parser_status": response.parser_status, "hit": response.parsed_label == row["target"]}
        return self.generate(self.model,self.processor,image,query["text"],128 if task == "crossvlad" else 1024)

    @torch.inference_mode()
    def _batch(self, items):
        task = items[0][2]
        if task == "imagenet":
            responses = self.image_generator.generate_labels([Path(i[6]) for i in items],items[0][7]["text"])
            return [{"text":r.raw_output,"label":r.parsed_label,"parser_status":r.parser_status,
                     "hit":r.parsed_label==item[4]["target"]} for r,item in zip(responses,items)]
        texts, images = [], []
        for item in items:
            query=item[7]["text"]
            texts.append(render_chat_template(self.processor,classification_messages(query).prompt_only,add_generation_prompt=True))
            with Image.open(item[6]) as image:
                images.append([image.convert("RGB")])
        tokenizer=self.processor.tokenizer
        original_side=tokenizer.padding_side
        try:
            tokenizer.padding_side="left"
            inputs=self.processor(text=texts,images=images,return_tensors="pt",padding=True)
        finally:
            tokenizer.padding_side=original_side
        inputs={key:value.to("cuda") for key,value in inputs.items()}
        limit=128 if task=="crossvlad" else 1024
        result=self.model.generate(**inputs,do_sample=False,max_new_tokens=limit,use_cache=True)
        results=result[:,inputs["input_ids"].shape[1]:].cpu().tolist()
        eos=self.model.generation_config.eos_token_id
        eos_ids=set(eos if isinstance(eos,(tuple,list)) else (eos,))
        pad_id=self.model.generation_config.pad_token_id
        if pad_id is None:
            pad_id=tokenizer.pad_token_id
        answers=[]
        for tokens in results:
            size=generated_length(tokens,eos_ids,pad_id)
            raw=self.processor.decode(tokens[:size],skip_special_tokens=True)
            answers.append({"text":raw,"new_tokens":size,"max_new_tokens":limit,"possibly_truncated":size>=limit})
        return answers

    def _disable(self, task, error):
        torch.cuda.empty_cache()
        self.audit[task] = {"enabled":False,"reason":type(error).__name__,"detail":str(error)[:240]}
        atomic(self.audit_path,self.audit)

    def _gate(self, task, start, pending):
        same_task = [item for item in pending[start:] if item[2] == task]
        size = self.sizes[task]
        if len(same_task) < size * 3:
            self.audit[task] = {"enabled":False,"reason":"Fewer than three representative groups remain"}
            atomic(self.audit_path,self.audit)
            return
        positions = (0, (len(same_task) - size)//2, len(same_task) - size)
        groups = [same_task[i:i+size] for i in positions]
        start_time = time.monotonic()
        serial = [[self._single(item) for item in rows] for rows in groups]
        serial_seconds = time.monotonic()-start_time
        try:
            start_time = time.monotonic()
            batched = [self._batch(rows) for rows in groups]
            batch_seconds = time.monotonic()-start_time
        except (torch.OutOfMemoryError, ValueError, RuntimeError, TypeError) as error:
            self._disable(task,error)
        else:
            match = batched==serial
            self.audit[task] = {"enabled":match and batch_seconds < serial_seconds,
                                "exact_output_parity":match,"gate_examples":size*3,
                                "size":size,"serial_seconds":serial_seconds,"batch_seconds":batch_seconds}
            atomic(self.audit_path,self.audit)
        for rows, answers in zip(groups, serial):
            self.pending_answers.update((item[0],answer) for item,answer in zip(rows,answers))

    def answer(self, index, pending):
        path, _, task, *_ = pending[index]
        if task not in self.audit:
            self._gate(task,index,pending)
        if path in self.pending_answers:
            return self.pending_answers.pop(path)
        if not self.audit[task]["enabled"]:
            return None
        candidates=[]
        for item in pending[index:index+self.sizes[task]]:
            if item[2]!=task or item[0] in self.pending_answers:
                break
            candidates.append(item)
        if len(candidates)<2:
            return None
        try:
            answers=self._batch(candidates)
            if len(answers)!=len(candidates):
                raise ValueError("Incorrect number of batched Gemma outputs")
        except (torch.OutOfMemoryError, ValueError, RuntimeError, TypeError) as error:
            self._disable(task,error)
            return None
        self.pending_answers.update((item[0],answer) for item,answer in zip(candidates,answers))
        return self.pending_answers.pop(path)
