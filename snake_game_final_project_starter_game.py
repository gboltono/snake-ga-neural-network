# importing libraries
import pygame
import time
import random
import learning_snake
import numpy as np

def move(net):
    outputs = net.forward()
    outputs += np.random.normal(0, 0.01, size=outputs.shape)
    directions = ['LEFT','RIGHT','UP','DOWN','STRAIGHT']
    choice = directions[np.argmax(outputs)]
    return choice

def quit_game():
    pygame.quit()
    quit()

# displaying Score function
def show_score(choice, color, font, size, show, score, game_window):
        # creating font object score_font
        score_font = pygame.font.SysFont(font, size)
        
        # create the display surface object 
        # score_surface
        score_surface = score_font.render('Score : ' + str(score), True, color)
        
        # create a rectangular object for the text
        # surface object
        score_rect = score_surface.get_rect()
        
        # displaying text
        game_window.blit(score_surface, score_rect)

# game over function
def game_over(show, steps, score, red, window_x, window_y, game_window):
    if show:
        # creating font object my_font
        my_font = pygame.font.SysFont('times new roman', 50)
        
        # creating a text surface on which text 
        # will be drawn
        game_over_surface = my_font.render(
            'Your Score is : ' + str(score), True, red)
        
        # create a rectangular object for the text 
        # surface object
        game_over_rect = game_over_surface.get_rect()
        
        # setting position of the text
        game_over_rect.midtop = (window_x/2, window_y/4)
        
        # blit will draw the text on screen
        game_window.blit(game_over_surface, game_over_rect)
        pygame.display.flip()
        
        # after 2 seconds we will quit the program
        time.sleep(2)
        
    return score, steps


# Main Function         
def run_game(net, show = False):
    snake_speed = 15

    # Window size
    window_x = 720
    window_y = 480
    block_size = 10

    board_width = window_x // block_size #grid width
    board_height = window_y // block_size #grid width
  
    black = None
    white = None
    red = None
    green = None
    blue = None

    game_window = None
    # defining colors
    if show == True:
        black = pygame.Color(0, 0, 0)
        white = pygame.Color(255, 255, 255)
        red = pygame.Color(255, 0, 0)
        green = pygame.Color(0, 255, 0)
        blue = pygame.Color(0, 0, 255)

        # Initialising pygame
        pygame.init()

        # Initialise game window
        pygame.display.set_caption('GeeksforGeeks Snakes')
        game_window = pygame.display.set_mode((window_x, window_y))

        # FPS (frames per second) controller
        fps = pygame.time.Clock()

    # defining snake default position
    snake_position = [100, 50]

    # defining first 4 blocks of snake body
    snake_body = [[100, 50],
                  [90, 50],
                  [80, 50],
                  [70, 50]
                  ]
    direction = 'RIGHT'
    
    # fruit position
    fruit_position = [random.randrange(1, (window_x//10)) * 10, 
                    random.randrange(1, (window_y//10)) * 10]

    fruit_spawn = True

##    net.set_snake_pos(snake_position)
##    net.set_fruit_pos(fruit_position)
##    net.set_dir(direction)
##    net.set_body(snake_body)
##
##    #normalize inputs
##    head_x = snake_position[0] // block_size // board_width - 1
##    head_y = snake_position[1] // block_size // board_height - 1
##    fruit_x = fruit_position[0] // block_size // board_width - 1
##    fruit_y = fruit_position[1] // block_size // board_height - 1
##    length = (len(snake_body)-1) // ((board_width * board_height)-1)
##
##    net.set_inputs([head_x, head_y, fruit_x, fruit_y, length, direction])

    steps = 0
    steps_since_fruit = 0
    score = 0
    while True:
        
        if show:
            # handling key events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return game_over(show,steps,score, red, window_x, window_y,game_window)
                    
        steps += 1;

        net.set_snake_pos(snake_position)
        net.set_fruit_pos(fruit_position)
        net.set_dir(direction)
        net.set_body(snake_body)

        #inputs
        head_x = snake_position[0] // block_size
        head_y = snake_position[1] // block_size
        
        fruit_x = fruit_position[0] // block_size 
        fruit_y = fruit_position[1] //block_size

        #print(str(head_x).zfill(2))
                
        length = (len(snake_body)-1) #// ((board_width * board_height)-1)

        max_distance = abs(head_x - fruit_x) + abs(head_y - fruit_y)
        timeout = max_distance * 2
        
        if steps_since_fruit > timeout:
            return game_over(show, steps, score, red, window_x, window_y, game_window)

        dir_map = {'UP':[1,0,0,0,0],
           'DOWN':[0,1,0,0,0],
           'LEFT':[0,0,1,0,0],
           'RIGHT':[0,0,0,1,0],
           'STRAIGHT':[0,0,0,0,1]}
        dir_encoded = dir_map[direction]
        net.set_inputs([head_x, head_y, fruit_x, fruit_y, length] + dir_encoded)
                    
        change_to = move(net)

        # If two keys pressed simultaneously
        # we don't want snake to move into two 
        # directions simultaneously
        if change_to == 'UP' and direction != 'DOWN':
            direction = 'UP'
        if change_to == 'DOWN' and direction != 'UP':
            direction = 'DOWN'
        if change_to == 'LEFT' and direction != 'RIGHT':
            direction = 'LEFT'
        if change_to == 'RIGHT' and direction != 'LEFT':
            direction = 'RIGHT'



        # Moving the snake
        if direction == 'UP':
            snake_position[1] -= 10
        if direction == 'DOWN':
            snake_position[1] += 10
        if direction == 'LEFT':
            snake_position[0] -= 10
        if direction == 'RIGHT':
            snake_position[0] += 10


        # Snake body growing mechanism
        # if fruits and snakes collide then scores
        # will be incremented by 10
        snake_body.insert(0, list(snake_position))
        if snake_position[0] == fruit_position[0] and snake_position[1] == fruit_position[1]:
            score += 1
            steps_since_fruit = 0
            fruit_spawn = False
        else:
            snake_body.pop()
            steps_since_fruit += 1

        if not fruit_spawn:
            fruit_position = [random.randrange(1, (window_x//10)) * 10, 
                              random.randrange(1, (window_y//10)) * 10]
            
        fruit_spawn = True
        if show == True:
            game_window.fill(black)
            
            for pos in snake_body:
                pygame.draw.rect(game_window, green,
                                 pygame.Rect(pos[0], pos[1], 10, 10))
            pygame.draw.rect(game_window, white, pygame.Rect(
                fruit_position[0], fruit_position[1], 10, 10))

        # Game Over conditions
        if snake_position[0] < 0 or snake_position[0] > window_x-10:
            return game_over(show,steps,score, red, window_x, window_y,game_window)
        if snake_position[1] < 0 or snake_position[1] > window_y-10:
            return game_over(show,steps,score, red, window_x, window_y,game_window)

        # Touching the snake body
        for block in snake_body[1:]:
            if snake_position[0] == block[0] and snake_position[1] == block[1]:
                return game_over(show,steps,score, red, window_x, window_y,game_window)
        

        # Refresh game screen
        if show == True:
            
            # displaying score continuously
            show_score(1, white, 'times new roman', 20, show, score, game_window)
            pygame.display.update()

            # Frame Per Second /Refresh Rate
            fps.tick(snake_speed)

    return score, steps
