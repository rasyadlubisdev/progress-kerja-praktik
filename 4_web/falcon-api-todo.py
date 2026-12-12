import falcon
import json
from datetime import datetime

todos = []
next_id = 1

class TodoListResource:
    ## GET ALL & NEW POST
    def on_get(self, req, resp):
        resp.status = falcon.HTTP_200
        resp.content_type = 'application/json'
        resp.text = json.dumps({
            'status': 'success',
            'data': todos,
            'count': len(todos)
        })

    def on_post(self, req, resp):
        global next_id

        try:
            # Request body
            raw_json = req.bounded_stream.read()
            data = json.loads(raw_json)

            # Validation
            if 'title' not in data or not data['title'].strip():
                resp.status = falcon.HTTP_400
                resp.content_type = 'application/json'
                resp.text = json.dumps({
                    'status': 'error',
                    'message': 'Title is required'
                })
                return

            # New Todo
            new_todo = {
                'id': next_id,
                'title': data['title'].strip(),
                'description': data.get('description', ''),
                'completed': False,
                'created_at': datetime.now().isoformat(),
                'updated_at': datetime.now().isoformat()
            }

            todos.append(new_todo)
            next_id += 1

            resp.status = falcon.HTTP_201
            resp.content_type = 'application/json'
            resp.text = json.dumps({
                'status': 'success',
                'data': new_todo
            })

        except json.JSONDecodeError:
            resp.status = falcon.HTTP_400
            resp.content_type = 'application/json'
            resp.text = json.dumps({
                'status': 'error',
                'message': 'Invalid JSON'
            })


class TodoItemResource:
    # GET, PUT, DELETE BY ID
    def on_get(self, req, resp, todo_id):
        try:
            todo_id = int(todo_id)
            todo = next((t for t in todos if t['id'] == todo_id), None)

            if todo:
                resp.status = falcon.HTTP_200
                resp.content_type = 'application/json'
                resp.text = json.dumps({
                    'status': 'success',
                    'data': todo
                })
            else:
                resp.status = falcon.HTTP_404
                resp.content_type = 'application/json'
                resp.text = json.dumps({
                    'status': 'error',
                    'message': f'Todo with id {todo_id} not found'
                })
        except ValueError:
            resp.status = falcon.HTTP_400
            resp.content_type = 'application/json'
            resp.text = json.dumps({
                'status': 'error',
                'message': 'Invalid todo ID'
            })

    def on_put(self, req, resp, todo_id):
        try:
            todo_id = int(todo_id)
            todo = next((t for t in todos if t['id'] == todo_id), None)

            if not todo:
                resp.status = falcon.HTTP_404
                resp.content_type = 'application/json'
                resp.text = json.dumps({
                    'status': 'error',
                    'message': f'Todo with id {todo_id} not found'
                })
                return

            # Request body
            raw_json = req.bounded_stream.read()
            data = json.loads(raw_json)

            # Update fields
            if 'title' in data:
                todo['title'] = data['title'].strip()
            if 'description' in data:
                todo['description'] = data['description']
            if 'completed' in data:
                todo['completed'] = bool(data['completed'])

            todo['updated_at'] = datetime.now().isoformat()

            resp.status = falcon.HTTP_200
            resp.content_type = 'application/json'
            resp.text = json.dumps({
                'status': 'success',
                'data': todo
            })

        except ValueError:
            resp.status = falcon.HTTP_400
            resp.content_type = 'application/json'
            resp.text = json.dumps({
                'status': 'error',
                'message': 'Invalid todo ID'
            })
        except json.JSONDecodeError:
            resp.status = falcon.HTTP_400
            resp.content_type = 'application/json'
            resp.text = json.dumps({
                'status': 'error',
                'message': 'Invalid JSON'
            })

    def on_delete(self, req, resp, todo_id):
        try:
            todo_id = int(todo_id)
            todo = next((t for t in todos if t['id'] == todo_id), None)

            if todo:
                todos.remove(todo)
                resp.status = falcon.HTTP_200
                resp.content_type = 'application/json'
                resp.text = json.dumps({
                    'status': 'success',
                    'message': f'Todo with id {todo_id} deleted successfully'
                })
            else:
                resp.status = falcon.HTTP_404
                resp.content_type = 'application/json'
                resp.text = json.dumps({
                    'status': 'error',
                    'message': f'Todo with id {todo_id} not found'
                })
        except ValueError:
            resp.status = falcon.HTTP_400
            resp.content_type = 'application/json'
            resp.text = json.dumps({
                'status': 'error',
                'message': 'Invalid todo ID'
            })


app = falcon.App()

app.add_route('/todos', TodoListResource())
app.add_route('/todos/{todo_id}', TodoItemResource())


if __name__ == '__main__':
    from wsgiref import simple_server

    print('Starting Falcon Todo API Server on http://localhost:8000')
    print('\nAvailable endpoints:')
    print('  GET    /todos          - Get all todos')
    print('  POST   /todos          - Create new todo')
    print('  GET    /todos/{id}     - Get todo by ID')
    print('  PUT    /todos/{id}     - Update todo by ID')
    print('  DELETE /todos/{id}     - Delete todo by ID')
    print('\nPress Ctrl+C to stop the server\n')

    httpd = simple_server.make_server('localhost', 8000, app)
    httpd.serve_forever()
