# packbench

How many items can you pack into one LLM request before the answers start to break?

Free plans that count **requests** instead of tokens (such as the free plan of Sakura AI Engine:
3,000 chat completions a month) reward packing many items into one request. Token-billed APIs do not.
packbench measures where packing breaks on a heavy task, how it breaks, and which prompt tricks keep it working.

Work in progress.

## License

MIT
