from datasets import DatasetDict, load_dataset

# Load individual splits
train = load_dataset('json', data_files='geofact_x_train.jsonl') #, split='train')
test = load_dataset('json', data_files='geofact_x_test.jsonl') #, split='test')

train = train.remove_columns('answers')
train = train.remove_columns('corrected_answer_list')

# Combine splits into a single DatasetDict
data = DatasetDict({
    'train': train['train'],
#    'train': train,
    'test': test['train']
})

# Push combined dataset to Hugging Face (make sure you're logged in)
data.push_to_hub("geofact-x/GeoFact-X")
