import falcon

app = falcon.App(middleware=[
    # You can add middleware components here
])

class HelloWorldResource:
    def on_get(self, req, resp):
        resp.status = falcon.HTTP_200
        resp.text = "Hello, World!"

app.add_route('/hello', HelloWorldResource())

if __name__ == '__main__':
    from wsgiref import simple_server

    httpd = simple_server.make_server('localhost', 8000, app)
    httpd.server_forever()
    