"""Column names shared by the generator, the models and the evaluation."""

DATE = "date"
VENDOR = "vendor_name"
MEMO = "memo"
AMOUNT = "amount"  # signed as a bank feed sees it: money in > 0, money out < 0
LABEL = "account"
VENDOR_ID = "vendor_id"  # generator ground truth, used ONLY to build the held-out-vendor split

# The only columns a model may read at prediction time.
FEATURE_COLUMNS = [VENDOR, MEMO, AMOUNT]
