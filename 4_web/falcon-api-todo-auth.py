import falcon
from falcon_auth import FalconAuthMiddleware, BasicAuthBackend
auth_backend = BasicAuthBackend(lambda username, password: username == 'user' and password == 'password')
app = falcon.App(middleware=[
    FalconAuthMiddleware(auth_backend, exempt_routes=['/public']),
])
class ProtectedResource:
    def on_get(self, req, resp):
        resp.status = falcon.HTTP_200
        resp.text = 'Authenticated resource'
class PublicResource:
    def on_get(self, req, resp):
        resp.status = falcon.HTTP_200
        resp.text = 'Public resource'

app.add_route('/protected', ProtectedResource())
app.add_route('/public', PublicResource())

if __name__ == '__main__':
    from wsgiref import simple_server
    httpd = simple_server.make_server('localhost', 8000, app)
    httpd.serve_forever()