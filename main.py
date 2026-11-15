from cyclopts import App

app = App()

@app.default
def main():
    print("Hello from lakeside!")


if __name__ == "__main__":
    main()
